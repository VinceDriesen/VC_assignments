from .utils.dataset_functions import create_dataset, load_images
from .src.train_model import training
from .src.test_model import test_model
import os

dirname = os.path.dirname(__file__)
dataset_location = os.path.join(dirname, "..", "dataset")
if not os.path.exists(dataset_location):
    os.mkdir(dataset_location)

CREATEDATASET = False
TESTING = True
TRAINING = True

def dataset_part():
    if CREATEDATASET:
        print("Creating dataset")
        print("\n \n \033[91m Letop dit werkt niet in WSL, het kan met workaround, maar dat kost teveel tijd \n\n\033[0m")
        print("Maak eerst fotos van pose a, daarna fotos van pose b en daarna foto's voor pose c!")
        print("Druk op 'a' voor pose a, 'b' voor pose b en 'c' voor pose c")
        print("Druk op 'q' om te stoppen met het maken van de dataset")
        create_dataset(location=dataset_location)
    elif os.path.exists(dataset_location):
        lenFiles_a = len([name for name in os.listdir(os.path.join(dataset_location, 'pose_a')) if os.path.isfile(os.path.join(dataset_location, 'pose_a', name))])
        lenFiles_b = len([name for name in os.listdir(os.path.join(dataset_location, 'pose_b')) if os.path.isfile(os.path.join(dataset_location, 'pose_b', name))])
        lenFiles_c = len([name for name in os.listdir(os.path.join(dataset_location, 'pose_c')) if os.path.isfile(os.path.join(dataset_location, 'pose_c', name))])
        print(f"Number of files in dataset: {lenFiles_a + lenFiles_b + lenFiles_c}")
        if lenFiles_a + lenFiles_b + lenFiles_c == 0:
            print("Dataset is empty, you first need to create a dataset")
            return
def training_part():
    print("Starting training")
    if not CREATEDATASET and TRAINING:
        print("Starting training")
        if not os.path.exists(os.path.join(dirname, "..", "output")):
            os.mkdir(os.path.join(dirname, "..", "output"))
        training(
            dataset_location=dataset_location,
            image_size=(64, 48),
            num_classes=3,
            batch_size=16,
            epochs=14,
            output_dir=os.path.join(dirname, "..", "output"),
            model_name="pose_model.keras"
        )

def test_part():
    print("Starting test")
    if not CREATEDATASET and TESTING:
        print("Starting test")
        test_model(
            model_path=os.path.join(dirname, "..", "output", "pose_model.keras"),
            camera_index=0,
            img_height=48,
            img_width=64,
            class_names=["pose_a", "pose_b", "pose_c"]
        )
    

def main():
    print("Running main function")
    dataset_part()
    training_part()
    test_part()
    

    



if __name__ == "__main__":
    main()