# Memifier (204454 Project) 

## 🚀 How to Use

Follow these simple steps to start matching your hand gestures with your favorite memes!

**1. Prepare Your Images**
* Create a folder named `dis_img` in the same directory as your Python script (the script will also auto-create this for you if missing).
* Drop your meme images into the `dis_img` folder. Supported formats: `.jpg`, `.png`, `.jpeg`, `.webp`, `.jfif`.

**2. Run the Program**
* Execute the script. The program will start in **PLAY MODE**.
* If you haven't configured any gestures yet, the system will prompt you to enter Setup/Record mode.

**3. Controls & Hotkeys**
* `O` : Toggle between **PLAY MODE** and **RECORD MODE**.
* `Q` : Quit the application.

**In RECORD MODE (Setup Phase):**
* `SPACE` : Record your current hand gesture and link it to the displayed image. (You can use 1 or up to 4 hands!).
* `S` : Skip the current image.
* `A` : Skip all images that have already been configured (fast-forward to new images).
* `O` : Exit setup and return to PLAY MODE.

**In PLAY MODE:**
* Simply perform the hand gestures you've recorded. If the system recognizes the shape and distance of your hands, the corresponding meme will pop up on the right side of the screen!

---

## 📖 About the Project

**Meme Gesture Controller** is an interactive, real-time Computer Vision application that allows users to trigger specific images (like memes) using custom hand gestures. 

Instead of relying on hard-coded rules (like "counting fingers"), this project uses an advanced **Template Matching approach**. It captures the 3D coordinates (landmarks) of your hands, normalizes them using mathematical translation and scaling, and calculates the Euclidean distance to compare your live hand shape against your saved gesture templates. 

**Key Features:**
* **Custom Gesture Recognition:** Teach the AI any hand pose (Peace sign, Mamma Mia, Absolute Cinema, etc.) without writing new logic.
* **Persistent Storage:** Saves your trained gestures into a `gestures_data.json` file.
* **Smart Auto-Cleanup:** Automatically detects and removes orphaned gesture data if the corresponding image file is deleted from the folder.
* **Left/Right & Palm/Back Detection:** Inherently distinguishes between left/right hands and palm orientations based on 3D geometric shapes.

---

## 🛠️ Libraries Used

This project relies on the following core libraries:

* **[Google MediaPipe](https://developers.google.com/mediapipe) (v0.10.32)**: The powerhouse behind the real-time, high-fidelity hand tracking and landmark extraction.
* **[OpenCV (cv2)](https://opencv.org/) (v2.4.2)**: Used for accessing the webcam, processing image frames, rendering UI text, and displaying the split-screen windows.
* **[NumPy](https://numpy.org/) (v4.13.0.92)**: Used for matrix operations and horizontally stacking (concatenating) the camera feed and meme images seamlessly.

*Built-in Python Modules used:* `os`, `json`, `math`, `time` (No installation required for these).

---

## 💻 Installation & Setup

### Prerequisites
* **Python**: This project is built and tested on **Python 3.14.3**. Make sure you have this version (or a compatible modern Python 3.x version) installed on your system. 

### Step-by-step Installation

**1. Clone or Download the Repository**
Ensure you have the main Python script (`main.py` or whatever you named it) in your working directory.

**2. Install Dependencies**
Open your terminal or command prompt and run the following command to install the required external libraries:

```bash
pip install mediapipe==0.10.32 numpy==2.4.2 opencv-python==4.13.0.92
```
(Note: Depending on your system environment, you might need to use pip3 instead of pip)

**3. Start the Application**
Once the installation is complete, you can run the application using:

```bash
python main.py
```
(Remember to use python3 if required by your OS)

---