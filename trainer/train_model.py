# trainer/train_model.py
import os
import argparse
import mlflow
import mlflow.keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from pathlib import Path

def build_model(num_classes, input_shape=(224,224,3)):
    # EfficientNetB0 base (weights imagenet)
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', input_shape=input_shape, pooling='avg'
    )
    base.trainable = False
    x = base.output
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs=base.input, outputs=outputs)
    return model

def get_datasets(data_dir, img_size=(224,224), batch_size=32, val_split=0.2, seed=123):
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size
    )
    class_names = train_ds.class_names
    # Prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, class_names

def main(args):
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.mlflow_experiment)

    # Create models output dir
    Path(args.model_out).mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names = get_datasets(
        args.data_dir, img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size, val_split=args.val_split
    )

    num_classes = len(class_names)
    model = build_model(num_classes, input_shape=(args.img_size, args.img_size, 3))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    checkpoint_path = os.path.join(args.model_out, "best_saved_model")
    # Save as saved_model directory via ModelCheckpoint with save_format="tf" isn't direct for Keras's ModelCheckpoint,
    # so we will save weights and then save the full model at end if best.
    weights_path = os.path.join(args.model_out, "best_weights.h5")
    checkpoint = ModelCheckpoint(weights_path, monitor='val_accuracy', save_best_only=True, save_weights_only=True)
    early = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=False)

    with mlflow.start_run() as run:
        mlflow.log_param("data_dir", args.data_dir)
        mlflow.log_param("img_size", args.img_size)
        mlflow.log_param("batch_size", args.batch_size)
        mlflow.log_param("epochs", args.epochs)
        mlflow.log_param("lr", args.lr)
        mlflow.log_param("classes", class_names)

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=[checkpoint, early],
            verbose=1
        )

        # load best weights if checkpoint saved
        if os.path.exists(weights_path):
            model.load_weights(weights_path)

        # Unfreeze base for fine-tuning if requested
        if args.fine_tune:
            base = model.layers[0]  # EfficientNetB0 base
            base.trainable = True
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.ft_lr),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.ft_epochs,
                callbacks=[early],
                verbose=1
            )

        # Save final model in TF SavedModel format
        final_saved_path = os.path.join(args.model_out, "saved_model")
        model.save(final_saved_path, include_optimizer=False)
        mlflow.log_artifacts(final_saved_path, artifact_path="model_saved")
        # Log as MLflow Keras model (wraps SavedModel)
        mlflow.keras.log_model(model, artifact_path="model_keras")

        # Log best metrics from history
        for k, v in history.history.items():
            # log last epoch values
            mlflow.log_metric(k, float(v[-1]))

        print("Saved model to:", final_saved_path)
        print("MLflow run id:", run.info.run_id)
        print("Class names:", class_names)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/data")
    parser.add_argument("--model_out", type=str, default="/models")
    parser.add_argument("--mlflow_uri", type=str, default="http://mlflow:5000")
    parser.add_argument("--mlflow_experiment", type=str, default="cricket_shot_experiment")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
    # fine-tune options
    parser.add_argument("--fine_tune", action="store_true")
    parser.add_argument("--ft_epochs", type=int, default=3)
    parser.add_argument("--ft_lr", type=float, default=1e-5)

    args = parser.parse_args()
    main(args)
