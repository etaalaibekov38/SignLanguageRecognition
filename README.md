# Sign Language Recognition — ASL Alphabet A–Z

A beginner-friendly, real-time **American Sign Language (ASL) Alphabet (A–Z)** recognition application built with **Python**, **OpenCV**, **MediaPipe**, **NumPy**, **Scikit-learn**, **Pickle**, and **Tkinter**.

---

## Features

- **Real-Time Webcam Hand Detection**: Tracks 21 hand landmarks and draws hand skeleton connections live at ~30 FPS.
- **Full ASL Alphabet (A–Z) Support**:
  - **24 Static Gestures** (`A–I`, `K–Y`): Classified in real time from 78 scale- and position-invariant hand-landmark features using a Scikit-learn model saved in `model.pkl`.
  - **2 Dynamic Motion Gestures** (`J` and `Z`): Tracked using a real-time fingertip trajectory recognizer (pinky tip for `J`, index tip for `Z`) combining a Scikit-learn motion classifier with geometric path verification and a live glowing motion trail.
- **Dataset Collection & Training Pipeline**: Record your own hand-landmark samples for every letter A–Z with `collect_data.py` and retrain `model.pkl` with `train_model.py`.
- **Word Builder**: Combine recognized letters into words and phrases with **Add Letter**, **Delete Last Letter**, **Clear Word**, **Add Space**, and **Speak Word** (offline text-to-speech).
- **Modern Dark-Blue, Purple & White Interface**: Displays the live webcam feed, large recognized letter, live confidence bar, top-3 predictions, and an interactive A–Z reference grid that highlights the currently recognized letter.
- **Safe Error Handling**: Gracefully handles unavailable webcams (with a **Retry Camera** button) and missing/corrupted `model.pkl` files (with a **Reload Model** button).

---

## Project Structure

```text
SignLanguageRecognition/
├── main.py                  # Main desktop application (GUI + live webcam recognition + Word Builder)
├── collect_data.py          # Interactive webcam dataset collector (A–Z) & starter dataset generator
├── train_model.py           # Scikit-learn model trainer (creates model.pkl)
├── gesture_utils.py         # MediaPipe hand tracker, feature extraction, J/Z motion recognizer, pickle helpers
├── requirements.txt         # Python library dependencies
├── model.pkl                # Pre-trained Scikit-learn model bundle (static + motion classifiers)
├── hand_landmarker.task     # MediaPipe 1.x hand landmarker model file (auto-downloaded if missing)
├── dataset/                 # CSV feature files for all 26 letters (A.csv through Z.csv)
└── README.md                # Beginner installation, training, and PyCharm setup guide
```

---

## 1. Install All Libraries

### Prerequisites
- **Python 3.9 – 3.12** (Python **3.12** is recommended for full MediaPipe compatibility).
- A working computer webcam.

### Install via Terminal (Windows PowerShell / Command Prompt)

Open a terminal inside the `SignLanguageRecognition` folder and run:

```powershell
# (Optional but recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all required libraries
pip install -r requirements.txt
```

> **Note on MediaPipe versions**: `gesture_utils.py` automatically supports **both** MediaPipe `1.x` (Tasks API with `hand_landmarker.task`) and older MediaPipe `0.10.x` (`mp.solutions.hands`). If `hand_landmarker.task` is ever removed, the app will automatically download it on startup when an internet connection is available.

---

## 2. Quick Start (Run Immediately with the Starter Model)

This project includes a starter dataset in `dataset/` and a pre-trained `model.pkl` so you can test the full app immediately:

```powershell
python main.py
```

> **Important Honesty Note About Accuracy**:
> The starter dataset in `dataset/` was bootstrapped from anatomical 3D hand-landmark templates and synthetic J/Z curves so every file works out of the box. **No gesture recognition system achieves 100% accuracy in real-world conditions**—lighting, webcam angle, background, and individual hand shapes all matter. For the highest accuracy with *your* hand and webcam, collect your own training data (Step 3) and retrain `model.pkl` (Step 4).

---

## 3. Collect Your Own Training Data (All 26 Letters A–Z)

Run the interactive webcam data collector:

```powershell
python collect_data.py
```

### Controls Inside the Collector Window
| Key | Action |
| --- | --- |
| `SPACE` | Start / pause recording (for `J` and `Z`, records one 25-frame motion trace) |
| `N` | Move to the **next** letter |
| `P` | Move to the **previous** letter |
| `R` | **Reset** (delete) existing samples for the current letter so you can record fresh personal data |
| `Q` or `ESC` | Save and quit |

### Tips for Collecting High-Quality Data
1. **Static letters (`A–I`, `K–Y`)**: Press `R` to clear starter data for the letter, form the ASL handshape in clear lighting, press `SPACE`, and gently tilt/move your hand slightly while collecting **80–120 samples** per letter.
2. **Motion letters (`J` and `Z`)**:
   - For **`J`**: Hold the `I` handshape (pinky finger up), press `SPACE`, and trace a smooth **J** curve downward and curving sideways/upward with your pinky. Record **20–40 clips**.
   - For **`Z`**: Point your index finger, press `SPACE`, and trace a clear **Z** zigzag (horizontal → diagonal down-back → horizontal). Record **20–40 clips**.
3. **Useful collector commands**:
   ```powershell
   # Jump directly to a specific letter (e.g., K) and replace its samples
   python collect_data.py --letter K --samples 100 --replace

   # View how many samples you have collected for every letter A–Z
   python collect_data.py --summary

   # Regenerate the baseline starter dataset if needed
   python collect_data.py --generate-starter --samples 150
   ```

---

## 4. Train the Machine Learning Model

After collecting your data, train the Scikit-learn classifiers and generate a fresh `model.pkl`:

```powershell
python train_model.py
```

What `train_model.py` does:
1. Loads `dataset/A.csv` through `dataset/Z.csv`.
2. Splits the dataset into 80% training and 20% validation sets.
3. Trains a **Calibrated RBF SVM** pipeline (`StandardScaler` + `CalibratedClassifierCV(SVC)`) for the 24 static letters (`A–I`, `K–Y`). *(You can also try Random Forest with `python train_model.py --classifier rf`.)*
4. Trains a **Random Forest** motion pipeline (`StandardScaler` + `RandomForestClassifier`) for `J`, `Z`, and non-gesture (`OTHER`) movements.
5. Prints a per-letter validation classification report and saves both models into `model.pkl` via `pickle`.

---

## 5. Run the Application in PyCharm

1. Open **PyCharm** → click **File → Open...** and select the `SignLanguageRecognition` folder.
2. Configure the Python interpreter:
   - Go to **Settings (Ctrl+Alt+S) → Project: SignLanguageRecognition → Python Interpreter**.
   - Select your **Python 3.12** interpreter (or create a new Virtualenv inside the project).
   - Open the PyCharm **Terminal** tab at the bottom and run:
     ```powershell
     pip install -r requirements.txt
     ```
3. Run the scripts directly in PyCharm:
   - Right-click **`main.py`** → **Run 'main'** to launch the live ASL Recognition GUI.
   - Right-click **`collect_data.py`** → **Run 'collect_data'** to collect personal webcam samples.
   - Right-click **`train_model.py`** → **Run 'train_model'** to retrain `model.pkl`.

---

## 6. Using the Application & Keyboard Shortcuts

- **Show a static ASL letter (`A–I`, `K–Y`)**: Hold your hand steady in front of the webcam until the letter and confidence bar stabilize.
- **Sign `J` or `Z`**:
  - **`J`**: Hold your pinky up (`I` pose) and smoothly trace a `J` hook in the air.
  - **`Z`**: Point your index finger and trace a `Z` zigzag in the air.
  - A glowing motion trail appears on the webcam feed and the recognized letter holds briefly so you can add it to your word.
- **Word Builder Buttons & Shortcuts**:
  - **+ Add Letter** (`Space` or `Enter`): Append the currently recognized letter.
  - **Delete Last Letter** (`Backspace`): Remove the last character.
  - **Clear Word** (`Esc`): Clear the entire word.
  - **Add Space**: Add a space between words.
  - **Speak Word**: Read the built word aloud using text-to-speech.
- **Visual Reference**: Click any letter tile (`A–Z`) at the bottom to read its handshape instruction.

---

## Troubleshooting

- **Webcam not opening**: Close apps using the camera (Zoom, Teams, browser tabs), check Windows **Settings → Privacy & security → Camera**, and click **Retry Camera** inside the app.
- **`model.pkl` missing**: Run `python collect_data.py --generate-starter` (or collect your own data with `python collect_data.py`), run `python train_model.py`, then click **Reload Model** in the app.
- **No sound when clicking "Speak Word"**: Make sure system speakers are unmuted and `pyttsx3` is installed (`pip install pyttsx3`). On Windows, the app also falls back to built-in Windows Speech synthesis automatically.
