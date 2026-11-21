import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from photo_measure_vision.spatial_reference import detect_reference
from photo_measure_vision.virtual_scene import make_virtual_scene, write_virtual_scene


class VirtualSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.intrinsics, cls.reference, cls.truth = make_virtual_scene(frame_count=3,width=320,height=213)

    def test_inference_frames_exclude_all_truth_geometry(self):
        allowed = {"image", "frame_index", "timestamp_s", "orientation_normalized", "intrinsics"}
        for frame in self.frames:
            self.assertEqual(set(frame), allowed)
        self.assertAlmostEqual(self.truth["expected_camera_baseline_m"], .44)

    def test_occlusion_labels_have_valid_camera_depth(self):
        for frame in self.truth["frames"]:
            labels, depth = frame["instance_labels"], frame["depth_z_m"]
            self.assertEqual(labels.shape, (213,320))
            self.assertEqual(depth.shape, labels.shape)
            self.assertEqual(set(np.unique(labels)), {0,1,2,3})
            self.assertTrue(np.isfinite(depth[labels>0]).all())
            self.assertTrue((depth[labels>0]>0).all())

    def test_object_pixels_backproject_to_true_box_surfaces(self):
        # This independently checks ray conventions and the z buffer, including
        # top and side surfaces, rather than duplicating rendering arithmetic.
        for frame in self.truth["frames"]:
            pose=np.asarray(frame["world_from_camera"])
            for obj in self.truth["objects"]:
                yy,xx=np.where(frame["instance_labels"]==obj["label_id"])
                indices=np.arange(0,len(xx),max(1,len(xx)//80))
                xx,yy=xx[indices],yy[indices]
                z=frame["depth_z_m"][yy,xx]
                camera=np.column_stack([(xx-self.intrinsics["cx"])*z/self.intrinsics["fx"],
                                         (yy-self.intrinsics["cy"])*z/self.intrinsics["fy"],z])
                world=camera@pose[:3,:3].T+pose[:3,3]
                low,high=np.asarray(obj["bounds_min_m"]),np.asarray(obj["bounds_max_m"])
                self.assertTrue(np.all(world>=low-1e-6))
                self.assertTrue(np.all(world<=high+1e-6))
                surface_error=np.minimum(np.abs(world-low),np.abs(world-high)).min(axis=1)
                self.assertLess(float(surface_error.max()),1e-6)

    def test_known_reference_is_detected_from_rgb(self):
        # Low-resolution square pose ambiguity is a legitimate pipeline result;
        # this renderer test checks decoding, not a guaranteed accepted pose.
        results=[detect_reference(f["image"],self.intrinsics,self.reference) for f in self.frames]
        self.assertTrue(all(0 in result["detected_ids"] for result in results))
        self.assertTrue(any(result["status"]=="found" for result in results))

    def test_depth_is_first_box_surface_not_hidden_back_face(self):
        for frame in self.truth["frames"]:
            pose=np.asarray(frame["world_from_camera"])
            origin=pose[:3,3]
            for obj in self.truth["objects"]:
                yy,xx=np.where(frame["instance_labels"]==obj["label_id"])
                selection=np.arange(0,len(xx),max(1,len(xx)//40))
                xx,yy=xx[selection],yy[selection]
                camera_rays=np.column_stack([(xx-self.intrinsics["cx"])/self.intrinsics["fx"],
                                             (yy-self.intrinsics["cy"])/self.intrinsics["fy"],np.ones(len(xx))])
                rays=camera_rays@pose[:3,:3].T
                with np.errstate(divide="ignore"):
                    distances_a=(np.asarray(obj["bounds_min_m"])-origin)/rays
                    distances_b=(np.asarray(obj["bounds_max_m"])-origin)/rays
                entry=np.minimum(distances_a,distances_b).max(axis=1)
                np.testing.assert_allclose(frame["depth_z_m"][yy,xx],entry,atol=1e-6,rtol=0)

    def test_deterministic_seed_reproduces_pixels_and_depth(self):
        frames,_,_,truth=make_virtual_scene(frame_count=3,width=320,height=213)
        for a,b in zip(frames,self.frames):
            np.testing.assert_array_equal(np.asarray(a["image"]),np.asarray(b["image"]))
        np.testing.assert_array_equal(truth["frames"][0]["depth_z_m"],self.truth["frames"][0]["depth_z_m"])

    def test_rotation_has_no_translation(self):
        _,_,_,truth=make_virtual_scene("pure_rotation",frame_count=3,width=160,height=120)
        self.assertEqual(truth["expected_camera_baseline_m"],0)
        poses=np.array([f["world_from_camera"] for f in truth["frames"]])
        self.assertGreater(np.linalg.norm(poses[0,:3,:3]-poses[-1,:3,:3]),.1)

    def test_geometry_outlier_changes_only_declared_dimension(self):
        _,_,_,truth=make_virtual_scene("size_outlier",frame_count=3,width=160,height=120)
        self.assertEqual(truth["expected_geometry_outliers"],["box-c"])
        np.testing.assert_allclose(truth["objects"][2]["dimensions_m"],[.286,.30,.18])
        np.testing.assert_allclose(truth["objects"][0]["dimensions_m"],[.22,.30,.18])

    def test_absent_marker_is_not_secretly_added_to_rgb(self):
        frames,k,ref,_=make_virtual_scene("missing_reference",frame_count=3,width=320,height=213)
        self.assertTrue(all(detect_reference(f["image"],k,ref)["status"]=="not_detected" for f in frames))

    def test_export_preserves_input_truth_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            result=write_virtual_scene(directory,frame_count=3,width=160,height=120)
            records=json.loads((result/"inputs/frames.json").read_text())
            self.assertEqual(set(records[0]),{"file","frame_index","timestamp_s","orientation_normalized"})
            self.assertFalse(any(path.suffix==".npz" for path in (result/"inputs").iterdir()))
            truth=json.loads((result/"truth/truth.json").read_text())
            with np.load(result/"truth"/truth["frames"][0]["arrays_file"],allow_pickle=False) as archive:
                self.assertEqual(set(archive.files),{"depth_z_m","instance_labels"})

    def test_bounds_reject_unbounded_or_nonfinite_requests(self):
        for kwargs in ({"frame_count":100},{"width":5000},{"seed":-1},{"noise_std":float("nan")},
                       {"translation_m":2},{"blur_sigma":-1},{"outlier_scale":2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_virtual_scene(**kwargs)


if __name__=="__main__":
    unittest.main()
