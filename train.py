import os
from tensorflow.keras.callbacks import EarlyStopping
from src.data_utils import build_h5_dataset, data_generator
from src.model_def import build_model

def run_training(train_csv, val_csv, image_dir, out_model_path='models/gender_classification_model.h5',
                 h5_path='data/dataset.h5', epochs=40, batch_size=32):
    os.makedirs(os.path.dirname(out_model_path) or '.', exist_ok=True)
    build_h5_dataset(train_csv, val_csv, image_dir, out_h5=h5_path)
    model = build_model()
    model.summary()

    with __import__('h5py').File(h5_path, 'r') as f:
        n_train = f['X_train'].shape[0]
        n_val = f['X_val'].shape[0]
    steps_per_epoch = max(1, n_train // batch_size)
    validation_steps = max(1, n_val // batch_size)

    from src.data_utils import data_generator
    train_gen = data_generator(h5_path, x_key="X_train", y_key="y_train", batch_size=32, augment=True, shuffle=False)
    val_gen   = data_generator(h5_path, x_key="X_val",   y_key="y_val",   batch_size=32, augment=False, shuffle=False)

    early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(train_gen, epochs=epochs, steps_per_epoch=steps_per_epoch,
              validation_data=val_gen, validation_steps=validation_steps, callbacks=[early])

    model.save(out_model_path)
    print('Saved model to', out_model_path)
