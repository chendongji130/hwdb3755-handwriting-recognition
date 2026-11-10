import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from page_optimization import rotation_matrix,transform_points,estimate_angle,optimize_page,assign_components,owner_crops,split_tall_bands
from page_segmentation import segment_page


class OptimizationTests(unittest.TestCase):
    def test_baseline_wrapper_keeps_exact_pixels_and_boxes(self):
        image=np.full((250,600),255,np.uint8)
        for y in [30,100,170]:
            for x in range(40,500,30):image[y:y+25,x:x+20]=30
        result=optimize_page(image,'baseline',{})
        native=segment_page(image)
        self.assertEqual([l.bbox for l in result['lines']],[l.bbox for l in native.lines])
        for a,b in zip(result['lines'],native.lines):np.testing.assert_array_equal(np.asarray(a.image),np.asarray(b.image))

    def test_expanded_rotation_and_inverse_coordinates(self):
        matrix,size=rotation_matrix((300,500),5)
        corners=transform_points([[-.5,-.5],[499.5,-.5],[499.5,299.5],[-.5,299.5]],matrix)
        self.assertTrue(np.all(corners>=-.50001))
        self.assertLessEqual(corners[:,0].max(),size[0]-.5+1e-6)
        p=np.array([[13.5,20.5],[400.5,210.5]])
        np.testing.assert_allclose(transform_points(transform_points(p,matrix),np.linalg.inv(matrix)),p,atol=1e-8)

    def test_estimated_angle_corrects_known_synthetic_rotation(self):
        image=np.full((500,900),255,np.uint8)
        for y in [100,190,280,370]:
            for x in range(100,800,40):image[y:y+25,x:x+22]=40
        matrix,size=rotation_matrix(image.shape,4)
        tilted=cv2.warpAffine(image,matrix[:2],size,borderValue=255)
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/optimization_v1.json').read_text(encoding='utf-8'))
        angle,_=estimate_angle(tilted,config['deskew'])
        self.assertLess(abs(angle+4),.4)

    def test_component_assignment_restores_small_cut_without_whole_line_binding(self):
        image=np.full((80,100),255,np.uint8);image[20:42,20:30]=30
        owner=np.zeros(image.shape,dtype=np.int32);owner[40:]=1
        config={'minimum_dominance':.7,'maximum_component_height_ratio':1.6}
        updated,stats=assign_components(image,owner,30,config)
        self.assertTrue(np.all(updated[20:42,20:30]==0))
        self.assertGreater(stats['reassigned_foreground_pixels'],0)
        image[20:65,40:45]=20
        _,stats=assign_components(image,owner,20,config)
        self.assertGreater(stats['unresolved_cross_region_components'],0)

    def test_region_crops_preserve_foreground_once(self):
        working=np.full((100,160),255,np.uint8)
        working[25:47,15:140]=35;working[55:75,20:145]=80
        boundary=np.rint(50+5*np.sin(np.arange(160)/20)).astype(int)
        owner=(np.arange(100)[:,None]>=boundary[None,:]).astype(np.int32)
        boxes,masks=owner_crops(working,owner,2,25)
        reconstructed=np.full_like(working,255);ink=0
        for box,mask in zip(boxes,masks):
            x0,y0,x1,y1=box;crop=working[y0:y1,x0:x1].copy();crop[~mask]=255
            reconstructed[y0:y1,x0:x1]=np.minimum(reconstructed[y0:y1,x0:x1],crop)
            ink+=int(np.count_nonzero(crop<255))
        np.testing.assert_array_equal(reconstructed,working)
        self.assertEqual(ink,int(np.count_nonzero(working<255)))

    def test_tall_last_band_can_recover_short_last_line(self):
        working=np.full((210,300),255,np.uint8)
        for y in [15,65,115]:working[y:y+20,20:260]=30
        working[165:180,20:70]=30
        boxes=[[18,13,262,37],[18,63,262,87],[18,113,262,182]]
        diagnostics={'peaks_y':[25,75,125],'character_scale_px':20.,'sigma_px':4.,'threshold_otsu':200.}
        config={'suspicious_height_ratio':1.5,'local_prominence_ratio':.04,'minimum_distance_scale_ratio':.9,'minimum_distance_pitch_ratio':.65}
        output,checks=split_tall_bands(working,boxes,diagnostics,config)
        self.assertEqual(len(output),4)
        self.assertLess(output[-1][2]-output[-1][0],output[-2][2]-output[-2][0])
        self.assertTrue(checks[-1]['split'])


if __name__=='__main__':unittest.main()
