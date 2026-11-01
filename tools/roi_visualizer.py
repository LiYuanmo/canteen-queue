import cv2
import numpy as np
import yaml
import os

class ROIVisualizer:
    def __init__(self, image_path, config_path='config/zones.yaml'):
        self.image_path = image_path
        self.config_path = config_path
        self.image = None
        self.points = []
        self.current_zone = []
        self.zones = []
        self.exclude_zones = []
        self.dining_zone = []
        self.mode = 'queue'
        self.dragging = False
        self.selected_point = None
        
    def load_image(self):
        self.image = cv2.imread(self.image_path)
        if self.image is None:
            print(f"Error: Could not load image {self.image_path}")
            return False
        return True
    
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                if config:
                    if 'queues' in config:
                        self.zones = [(z['name'], z['roi']) for z in config['queues']]
                    if 'exclude_rois' in config:
                        self.exclude_zones = config['exclude_rois']
                    if 'dining_zone' in config and config['dining_zone']:
                        self.dining_zone = config['dining_zone']
    
    def save_config(self):
        config = {
            'queues': [{'name': name, 'roi': roi} for name, roi in self.zones],
            'exclude_rois': self.exclude_zones,
            'dining_zone': self.dining_zone if self.dining_zone else None
        }
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
        print(f"Config saved to {self.config_path}")
    
    def draw(self):
        display = self.image.copy()
        
        for name, roi in self.zones:
            pts = np.array(roi, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(display, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(display, name, (roi[0][0], roi[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if self.dining_zone:
            pts = np.array(self.dining_zone, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(display, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
            cv2.putText(display, '就餐区', (self.dining_zone[0][0], self.dining_zone[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        for roi in self.exclude_zones:
            pts = np.array(roi, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(display, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        
        if self.current_zone:
            for i, (x, y) in enumerate(self.current_zone):
                cv2.circle(display, (x, y), 5, (255, 0, 0), -1)
                if i > 0:
                    cv2.line(display, self.current_zone[i-1], (x, y), (255, 0, 0), 2)
        
        return display
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.mode == 'queue':
                self.current_zone.append((x, y))
            elif self.mode == 'dining':
                self.current_zone.append((x, y))
            elif self.mode == 'exclude':
                self.current_zone.append((x, y))
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.current_zone:
                if len(self.current_zone) >= 3:
                    if self.mode == 'queue':
                        name = f'排队区{len(self.zones) + 1}'
                        self.zones.append((name, self.current_zone.copy()))
                    elif self.mode == 'dining':
                        self.dining_zone = self.current_zone.copy()
                    elif self.mode == 'exclude':
                        self.exclude_zones.append(self.current_zone.copy())
                self.current_zone.clear()
        
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.current_zone.clear()
    
    def run(self):
        if not self.load_image():
            return
        
        self.load_config()
        
        cv2.namedWindow('ROI Visualizer')
        cv2.setMouseCallback('ROI Visualizer', self.mouse_callback)
        
        print("ROI Visualizer Instructions:")
        print("  - Left click: Add point")
        print("  - Right click: Close polygon")
        print("  - Middle click: Cancel current polygon")
        print("  - Keys:")
        print("    q: Queue zone mode (green)")
        print("    d: Dining zone mode (yellow)")
        print("    e: Exclude zone mode (red)")
        print("    s: Save config")
        print("    r: Remove last zone")
        print("    ESC: Exit")
        
        while True:
            display = self.draw()
            
            mode_text = f"Mode: {self.mode}"
            cv2.putText(display, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('ROI Visualizer', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                self.mode = 'queue'
                self.current_zone.clear()
            elif key == ord('d'):
                self.mode = 'dining'
                self.current_zone.clear()
            elif key == ord('e'):
                self.mode = 'exclude'
                self.current_zone.clear()
            elif key == ord('s'):
                self.save_config()
            elif key == ord('r'):
                if self.zones:
                    self.zones.pop()
                elif self.exclude_zones:
                    self.exclude_zones.pop()
                elif self.dining_zone:
                    self.dining_zone = []
            elif key == 27:
                break
        
        cv2.destroyAllWindows()

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python roi_visualizer.py <image_path>")
        sys.exit(1)
    
    visualizer = ROIVisualizer(sys.argv[1])
    visualizer.run()