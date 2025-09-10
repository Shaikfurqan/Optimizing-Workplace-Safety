
## 🛠️ Features

* ✅ Real-time detection via **webcam**
* ✅ Detection from **uploaded videos**
* ✅ Detection on **static images**
* ✅ FastAPI backend with video streaming support
* ✅ Supports both **custom-trained model (`best.pt`)** and pretrained YOLOv8


## ⚡ Installation

1. Clone the repository

   ```bash
   git clone https://github.com/Shaikfurqan/Optimizing-Workplace-Safety
   cd Optimizing-Workplace-Safety
   ```

2. Create and activate a virtual environment

   ```bash
   python -m venv venv
   venv\Scripts\activate   # On Windows
   source venv/bin/activate  # On Linux/Mac
   ```

3. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

### 1️⃣ Run detection on images

```bash
python image.py
```

### 2️⃣ Run detection on webcam

```bash
python inference.py
```

### 3️⃣ Start FastAPI web app

```bash
uvicorn app:app --reload
```

Then open 👉 `http://127.0.0.1:8000` in your browser.

---

## 📊 Results

* Detects **helmets** (class 12) and **vests** (class 16).
* Annotated frames are displayed in real-time.
* Can be extended to other PPE like gloves, goggles, etc.

---

## 🔮 Future Enhancements

* 🚀 Add alerts (email/SMS) for non-compliance
* 📱 Deploy as a mobile app
* ☁️ Deploy on cloud for live CCTV monitoring

---

## 🧰 Tech Stack

* **Python**
* **YOLOv8** (Ultralytics)
* **OpenCV**
* **FastAPI**
* **HTML/CSS (Frontend)**

---

## 👤 Author

**Shaik Furqan**
📌 Aspiring Data Scientist & Python Developer
🔗 [LinkedIn](https://www.linkedin.com/in/shaikfurqan) | [GitHub](https://github.com/Shaikfurqan)
