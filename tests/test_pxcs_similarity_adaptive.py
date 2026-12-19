"""Behavioral regressions for content-aware grouping and reference planning."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from pxcs_core.archive import CreateOptions, create_archive, extract_archive, verify_archive
from pxcs_core.creation import similarity
from pxcs_core.creation.planning import _plan_reference_tree
from pxcs_core.creation.planning import _thumbnail_batch_size
from pxcs_core.creation.entry import summary_text
from pxcs_core.models import CreateStats, ImageProbe, WorkItem
from pxcs_core.paths import SourceFile
from pxcs_core.container import ArchiveReader, PxcsFormatError
from pxcs_core.settings import load_settings
from pxc_core.i18n import configure

def descriptor(gray):
    gray=np.asarray(gray,dtype=np.int16)
    return np.stack([gray,gray,gray,gray,np.full_like(gray,255)],axis=2)


class AdaptiveGroupingTest(unittest.TestCase):
    def test_thumbnail_jpeg_draft_rounding_keeps_header_aspect_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.jpg'
            Image.new('RGB',(997,1703),'blue').save(p)
            self.assertEqual(similarity.thumbnail(p).shape,(120,70,5))

    def test_thumbnail_parallelism_respects_explicit_memory_budget(self):
        item=WorkItem(SourceFile(Path('unused'),'unused'),(),ImageProbe('PNG',4000,6000,'RGBA',False))
        self.assertEqual(_thumbnail_batch_size([item],24,256*1024*1024),1)
        self.assertLessEqual(_thumbnail_batch_size([item],24),6)

    def test_config_normalizes_invalid_similarity_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.json'
            p.write_text(json.dumps({'create':{'similarity_method':'bad','similarity_size':9999,
                'similarity_match':float('nan'),'similarity_tolerance':-10}}),encoding='utf-8')
            import os
            with mock.patch.dict(os.environ,{'PXCS_CONFIG':str(p)}):
                settings=load_settings()['create']
            self.assertEqual(settings['similarity_method'],'adaptive')
            self.assertEqual(settings['similarity_size'],256)
            self.assertEqual(settings['similarity_match'],.5)
            self.assertEqual(settings['similarity_tolerance'],0)

    def test_cli_passes_similarity_options_to_actual_creation(self):
        import pxcs
        from pxcs_core.settings import DEFAULT_SETTINGS
        import copy, contextlib, io
        settings=copy.deepcopy(DEFAULT_SETTINGS)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'x.pxcs'
            with mock.patch.object(pxcs,'load_settings',return_value=settings), \
                 mock.patch.object(pxcs,'create_archive',return_value=CreateStats()) as create, \
                 contextlib.redirect_stdout(io.StringIO()):
                code=pxcs.main(['create','-i',str(Path(tmp)),'-o',str(out),
                    '--similarity','legacy','--similarity-size','160',
                    '--similarity-match','0.7','--similarity-tolerance','5','--quiet'])
            self.assertEqual(code,0)
            options=create.call_args.args[2]
            self.assertEqual((options.similarity_method,options.similarity_size,
                options.similarity_match,options.similarity_tolerance),('legacy',160,.7,5))

    def test_normal_mode_honors_memory_cross_key_settings_and_partial_exit_code(self):
        import pxcs
        from pxcs_core.settings import DEFAULT_SETTINGS
        import copy,contextlib,io
        settings=copy.deepcopy(DEFAULT_SETTINGS)
        settings['normal_mode']['pause_on_finish']=False
        settings['create'].update(memory_limit_mb=64,decode_raw=True,key_ref_scope='folder',
            key_ref_distance=4,key_ref_min_saving=.7,similarity_size=160)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pxcs,'create_archive',return_value=CreateStats(skipped=1)) as create, \
                 contextlib.redirect_stdout(io.StringIO()):
                code=pxcs._run_normal_create(Path(tmp),settings)
            self.assertEqual(code,3)
            options=create.call_args.args[2]
            self.assertEqual(options.memory_limit_mb,64)
            self.assertTrue(options.decode_raw)
            self.assertEqual((options.key_ref_scope,options.key_ref_distance,
                options.key_ref_min_saving,options.similarity_size),('folder',4,.7,160))

    def test_normal_mode_preserves_selfcheck_failure_exit_code(self):
        import pxcs
        from pxcs_core.container import PxcsSelfCheckError
        from pxcs_core.settings import DEFAULT_SETTINGS
        import copy,contextlib,io
        settings=copy.deepcopy(DEFAULT_SETTINGS);settings['normal_mode']['pause_on_finish']=False
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pxcs,'create_archive',side_effect=PxcsSelfCheckError('selfcheck')), \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pxcs._run_normal_create(Path(tmp),settings),4)

    def test_thumbnail_keeps_aspect_ratio_and_never_exceeds_long_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'t.png'
            for size,shape in [((300,600),(120,60,5)),((900,300),(40,120,5)),((20,20),(120,120,5)),((1,1000),(120,1,5))]:
                Image.new('RGB',size,'blue').save(p)
                self.assertEqual(similarity.thumbnail(p).shape,shape)

    def test_tolerance_boundary_does_not_modify_image_data(self):
        a=descriptor(np.zeros((20,20)));b=a.copy();b[...,:4]=3
        before=b.copy()
        self.assertEqual(similarity.metrics(a,b)[0],1)
        self.assertEqual(similarity.metrics(a,b,tolerance=2)[0],0)
        np.testing.assert_array_equal(before,b)

    def test_color_and_alpha_cannot_hide_behind_identical_gray(self):
        a=descriptor(np.zeros((20,20)))
        color=a.copy();color[...,1]=100
        alpha=a.copy();alpha[...,4]=0
        self.assertEqual(similarity.metrics(a,color)[0],0)
        self.assertEqual(similarity.metrics(a,alpha)[0],0)

    def test_white_background_does_not_merge_different_foregrounds(self):
        a=np.full((120,80),255,np.int16);a[30:70,20:60]=0
        b=np.full_like(a,255);b[30:70,20:60]=150
        match,edges,_=similarity.metrics(descriptor(a),descriptor(b))
        self.assertGreater(match,.5)
        self.assertLess(edges,.25)
        self.assertEqual(similarity.cluster([0,1],[descriptor(a),descriptor(b)]),[[0],[1]])

    def test_variant_can_match_later_representative(self):
        # A -> B -> C: local edits cover 40% then 80%; C has <50% in common
        # with A but >50% with B. A-only grouping incorrectly splits C.
        a=np.zeros((120,100),np.int16)
        b=a.copy();b[:48]=100
        c=b.copy();c[48:96]=100
        self.assertLess(similarity.metrics(descriptor(a),descriptor(c))[0],.5)
        self.assertEqual(similarity.cluster(['a','b','c'],list(map(descriptor,[a,b,c]))),[['a','b','c']])

    def test_unreadable_thumbnail_is_isolated(self):
        a=descriptor(np.zeros((20,20)))
        self.assertEqual(similarity.cluster([0,1,2],[a,None,a]),[[0,2],[1]])

    def test_one_failed_thumbnail_does_not_disable_other_reference_chains(self):
        a=descriptor(np.zeros((20,20)))
        b=a.copy();b[2:4,...,:4]=100
        c=b.copy();c[8:10,...,:4]=100
        parents=similarity.plan_tree([a,None,b,c],0)
        self.assertEqual(parents[3],2)
        self.assertEqual(parents[1],0)

    def test_tree_topology_depth_and_children_are_bounded_and_deterministic(self):
        rng=np.random.default_rng(18)
        a=rng.integers(0,255,(24,32),dtype=np.int16)
        thumbs=[]
        for i in range(180):
            b=a.copy();b[i%24,:]=i%255;thumbs.append(descriptor(b))
        parents=similarity.plan_tree(thumbs,0,max_depth=3,max_children=2)
        self.assertEqual(parents,similarity.plan_tree(thumbs,0,max_depth=3,max_children=2))
        depths=[0]*len(parents);children=[0]*len(parents)
        for i,p in enumerate(parents[1:],1):
            self.assertLess(p,i);depths[i]=depths[p]+1;children[p]+=1
        self.assertLessEqual(max(depths),3)
        self.assertLessEqual(max(children[1:]),2)

    def test_lossy_parent_ranking_uses_quantized_not_exact_residuals(self):
        rng=np.random.default_rng(38)
        target=np.full((64,64),128,np.int16)
        noisy=target+rng.integers(-2,3,target.shape,dtype=np.int16)
        block=target.copy();block[:16]=100
        thumbs=list(map(descriptor,[noisy,block,target]))
        self.assertEqual(similarity.plan_tree(thumbs,0,quant=0)[2],1)
        self.assertEqual(similarity.plan_tree(thumbs,0,quant=12)[2],0)

    def test_16bit_thumbnail_does_not_saturate_every_bright_pixel_to_white(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'16.png'
            a=np.zeros((120,120),np.uint16);a[:,60:]=65535
            Image.fromarray(a).save(p)
            t=similarity.thumbnail(p)
            self.assertEqual(t[60,10,0],0)
            self.assertEqual(t[60,100,0],255)

    def test_lossless_real_pixels_preserved_through_group_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'src';src.mkdir()
            rng=np.random.default_rng(19);a=rng.integers(0,255,(96,120,3),dtype=np.uint8)
            for i in range(12):
                b=a.copy();b[i:i+12,:30]=i*10;Image.fromarray(b).save(src/f'{i:03}.png')
            out=root/'a.pxcs'
            stats=create_archive(out,[str(src)],CreateOptions(quiet=True,progress=False,threads=2,residual_codec='zlib'))
            self.assertEqual(stats.skipped,0)
            self.assertEqual(verify_archive(out).failed,0)
            restored=root/'restored'
            self.assertEqual(extract_archive(out,restored,quiet=True).extracted,12)
            for f in src.iterdir():
                with Image.open(f) as x,Image.open(restored/f.name) as y:
                    np.testing.assert_array_equal(np.asarray(x),np.asarray(y))

    def test_legacy_grouping_remains_selectable(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'src';src.mkdir()
            Image.new('RGB',(24,24),'blue').save(src/'a.png')
            with mock.patch.object(similarity,'thumbnail',side_effect=AssertionError('adaptive called')):
                create_archive(Path(tmp)/'a.pxcs',[str(src)],CreateOptions(quiet=True,progress=False,similarity_method='legacy'))

    def test_fast_16bit_residual_falls_back_to_pxc_not_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'src';src.mkdir()
            rng=np.random.default_rng(29)
            a=rng.integers(0,65536,(96,128),dtype=np.uint16)
            b=a.copy();b[:8,:8]^=7
            Image.fromarray(a).save(src/'a.png');Image.fromarray(b).save(src/'b.png')
            out=root/'x.pxcs'
            stats=create_archive(out,[str(src)],CreateOptions(quiet=True,progress=False,residual_codec='zlib'))
            self.assertEqual(stats.deltas,1)
            with ArchiveReader(out) as reader:
                self.assertEqual(reader.entries[1].codec,'pxc_residual')
            self.assertEqual(verify_archive(out).failed,0)
            restored=root/'restored'
            self.assertEqual(extract_archive(out,restored,quiet=True).extracted,2)
            with Image.open(restored/'b.png') as actual:
                np.testing.assert_array_equal(np.asarray(actual),b)

    def test_missing_thumbnail_and_shape_mismatch_do_not_break_other_links(self):
        a=descriptor(np.zeros((24,24)))
        b=a.copy();b[2:4,...,:4]=80
        c=b.copy();c[6:8,...,:4]=80
        parents=similarity.plan_tree([None,a,b,c,descriptor(np.zeros((12,12)))],0)
        self.assertEqual(parents[3],2)
        self.assertEqual(parents[4],0)

    def test_nonzero_key_index_only_references_available_members(self):
        a=descriptor(np.zeros((24,24)))
        parents=similarity.plan_tree([None,None,a,a,a],2,max_depth=1)
        self.assertEqual(parents,[-1,-1,-1,2,2])

    def test_invalid_options_rejected_before_output(self):
        for kw in [dict(similarity_method='bad'),dict(similarity_size=0),dict(similarity_match=float('nan')),
                   dict(similarity_match=0),dict(similarity_tolerance=-1)]:
            with self.assertRaises(PxcsFormatError):
                create_archive(Path('unused.pxcs'),[],CreateOptions(**kw))

    def test_summary_includes_previously_hidden_pixel_keyframes(self):
        configure('chinese_simp')
        result=summary_text(CreateStats(images=506,keyframes=10,deltas=314,raw_images=181,dups=1),Path('x.pxcs'))
        self.assertIn('10 像素关键帧',result)
        self.assertIn('506 图',result)


if __name__=='__main__':unittest.main()
