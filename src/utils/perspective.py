import cv2
import numpy as np

class PerspectiveTransformer:
    def __init__(self):
        self.M = None
        self.M_inv = None
    
    def set_transform(self, src_points, dst_points):
        """设置透视变换矩阵"""
        src = np.float32(src_points)
        dst = np.float32(dst_points)
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.M_inv = cv2.getPerspectiveTransform(dst, src)
    
    def transform_point(self, point):
        """变换单个点"""
        if self.M is None:
            return point
        pt = np.float32([[point[0], point[1]]])
        transformed = cv2.perspectiveTransform(pt[None, :, :], self.M)
        return (int(transformed[0, 0, 0]), int(transformed[0, 0, 1]))
    
    def transform_points(self, points):
        """变换多个点"""
        if self.M is None:
            return points
        pts = np.float32(points)
        transformed = cv2.perspectiveTransform(pts[None, :, :], self.M)
        return [(int(p[0, 0]), int(p[0, 1])) for p in transformed]
    
    def transform_box(self, box):
        """变换检测框的四个角点"""
        if self.M is None:
            return box
        x1, y1, x2, y2 = box
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        transformed = self.transform_points(corners)
        return transformed
    
    def warp_frame(self, frame, output_size):
        """对整个帧进行透视变换"""
        if self.M is None:
            return frame
        return cv2.warpPerspective(frame, self.M, output_size)
    
    def from_config(self, config):
        """从配置加载变换参数"""
        if 'perspective' in config:
            perspective = config['perspective']
            src_points = perspective.get('src_points')
            dst_points = perspective.get('dst_points')
            if src_points and dst_points:
                self.set_transform(src_points, dst_points)
    
    def get_default_transform(self, frame_shape):
        """获取默认透视变换（用于示例）"""
        h, w = frame_shape[:2]
        
        src_points = [
            [0, h],
            [w, h],
            [w, 0],
            [0, 0]
        ]
        
        dst_points = [
            [0, h],
            [w, h],
            [int(w * 0.8), 0],
            [int(w * 0.2), 0]
        ]
        
        self.set_transform(src_points, dst_points)