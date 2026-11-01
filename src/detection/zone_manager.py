from shapely.geometry import Polygon, Point
import numpy as np

class ZoneManager:
    def __init__(self):
        self.zones = {}
        self.exclude_zones = []
        self.dining_zone = None
    
    def load_zones_from_config(self, config):
        """从配置加载多边形区域定义"""
        if 'queues' in config:
            for zone in config['queues']:
                name = zone.get('name')
                vertices = zone.get('roi')
                if name and vertices:
                    self.zones[name] = Polygon(vertices)
        
        if 'exclude_rois' in config:
            for vertices in config['exclude_rois']:
                if vertices:
                    self.exclude_zones.append(Polygon(vertices))
        
        if 'dining_zone' in config and config['dining_zone']:
            self.dining_zone = Polygon(config['dining_zone'])
    
    def _get_foot_point(self, box):
        """获取检测框底部中心点（足部锚定）"""
        x1, y1, x2, y2 = box
        return Point((x1 + x2) / 2, y2)
    
    def is_point_in_exclude_zone(self, point):
        """判断点是否在排除区内"""
        for zone in self.exclude_zones:
            if zone.contains(point):
                return True
        return False
    
    def get_zone_for_box(self, box):
        """根据检测框底部中心点判断所属区域"""
        foot_point = self._get_foot_point(box)
        
        if self.is_point_in_exclude_zone(foot_point):
            return None
        
        for name, zone in self.zones.items():
            if zone.contains(foot_point):
                return name
        
        return None
    
    def is_in_dining_zone(self, box):
        """判断检测框是否在就餐区内"""
        if self.dining_zone is None:
            return False
        foot_point = self._get_foot_point(box)
        return self.dining_zone.contains(foot_point)
    
    def count_in_zones(self, boxes):
        """统计各区域人数"""
        counts = {name: 0 for name in self.zones}
        dining_count = 0
        
        for box in boxes:
            if self.is_point_in_exclude_zone(self._get_foot_point(box)):
                continue
            
            zone_name = self.get_zone_for_box(box)
            if zone_name:
                counts[zone_name] += 1
            elif self.is_in_dining_zone(box):
                dining_count += 1
        
        return counts, dining_count
    
    def get_zone_vertices(self, zone_name):
        """获取区域顶点坐标"""
        zone = self.zones.get(zone_name)
        if zone:
            return list(zone.exterior.coords)
        return None