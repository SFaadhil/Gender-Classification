import argparse
import os
from src import utils
from src import train as train_module
from src import infer as infer_module

YOLO_URL = 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov8n-face.pt'
MODELS_DIR = 'models'
DATA_DIR = 'data'

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train','infer'], required=True)
    p.add_argument('--train_csv', default='path/to/train_labels.csv')
    p.add_argument('--val_csv', default='path/to/val_labels.csv')
    p.add_argument('--image_dir', default='path/to/images')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--camera', type=int, default=0)
    args = p.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    yolo_path = os.path.join(MODELS_DIR, 'yolov8n-face.pt')
    model_path = os.path.join(MODELS_DIR, 'gender_classification_model.h5')

    if not os.path.exists(yolo_path):
        ok = utils.download_file(YOLO_URL, yolo_path)
        if not ok:
            raise SystemExit('Cannot download YOLO weights; please download manually')

    if args.mode == 'train':
        train_module.run_training(args.train_csv, args.val_csv, args.image_dir, out_model_path=model_path, epochs=args.epochs)
    else:
        if not os.path.exists(model_path):
            raise SystemExit('Trained model not found. Run training first.')
        infer_module.run_inference(yolo_path, model_path, camera_index=args.camera)
