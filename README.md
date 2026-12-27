# Auto-Embedding Generative Adversarial Network (AEGAN) for High-Resolution Image Synthesis

[![GitHub](https://img.shields.io/badge/GitHub-Repo-blue)](https://github.com/Manognya86/Manognya86-AE-GAN-SRGAN-for-Hi-Res-Image-Synthesis-PyTorch.git)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A deep learning system that transforms low-resolution images into high-quality outputs (up to 512x512) using a two-stage GAN architecture. Developed by **Team R2D2** for the course **CIS 579 - Artificial Intelligence**.

---

![Three photographs from 1905 to 1915: the gray input, the restored picture, and the real colors](restore/results/before_after.jpg)

*Left: what the program gets. Middle: what it makes of it. Right: the real colors, known from three plates taken through color filters.*

## 🆕 Version 2: restore old photographs

*Added in December 2026 by Manognya Lokesh Reddy. It lives in [`restore/`](restore/); the first version is described [below](#-features).*

The first version pressed every picture into a square, cleaned it with one network and enlarged it with another. It could not add color. Version 2 works in two steps:

1. **Color.** [DDColor](https://github.com/piddnad/DDColor) (ICCV 2023) looks at the gray picture and suggests a color for every point. The brightness of the photograph stays exactly as it was.
2. **Size.** [DAT-2](https://github.com/zhengchen1999/DAT) (ICCV 2023), trained by Philip Hofmann on photographs that were damaged on purpose, makes the picture four times as wide and high and repairs noise and blur on the way. Large pictures are done in overlapping tiles, so a laptop graphics card is enough.

### Try it

```bash
pip install -r restore/requirements.txt
python -m restore.app                        # a web page on http://127.0.0.1:8000
python -m restore old.jpg new.png            # or without the page
```

The weights (about 1 GB) are downloaded from Hugging Face on first use. After that, no picture leaves your computer.

### How good is it?

For most old photographs nobody knows the real colors. For these, somebody does: between 1905 and 1915 Sergei Prokudin-Gorskii photographed the Russian Empire
with a blue, a green and a red filter. The [Library of Congress](https://www.loc.gov/collections/prokudin-gorskii/) has scanned the plates.
For the test, 23 of his photographs were made gray, and the program had to bring the color back.

| Average distance to the real colors (Lab, smaller is better) | |
|---|---:|
| Left gray | 18.7 |
| Colorized | **17.5** |

In 14 of 23 photographs the guess was closer to the real colors than gray. **It is still a guess:** a blue coat can come back green, and the web page says so.

Then the same photographs were made four times smaller and saved as JPEG, and every method had to enlarge them:

| | Likeness (DINOv2) | SSIM | PSNR | Time per photograph |
|---|---:|---:|---:|---:|
| Ordinary enlarging (bicubic) | 0.814 | 0.690 | 25.9 dB | – |
| ESRGAN, the network of the first version | 0.743 | 0.660 | 24.7 dB | 0.3 s |
| **DAT-2, version 2** | 0.788 | 0.648 | 24.1 dB | 1.9 s |
| ATD, a second choice (`--upscaler atd`) | 0.788 | 0.648 | 24.1 dB | 3.6 s |

Likeness compares what a picture shows, 1 means the same. SSIM and PSNR compare point by point. The time was measured on an RTX 4050 laptop card.

**Sharper is not the same as truer.** Ordinary enlarging is blurry, but it stays closest to the original in all three numbers, because it invents nothing. A network draws clean edges and textures, and some of them were never there. Of the networks, DAT-2 and ATD keep better what a picture shows than ESRGAN, and they do not enlarge the marks of the JPEG compression the way it does. DAT-2 is as good as ATD and faster. So use this step to look at a photograph, not to prove what was in it.

`python -m restore.evaluate` repeats the test.

### Also changed in the first version

* The secret keys are no longer part of the repository. `local_settings.py` creates new ones on every computer.
* The database with test accounts was removed. `python database.py create` makes a new one with one administrator, `admin`. Choose the password before that with `DEFAULT_ADMIN_PASSWORD` in `.env`; without it, a random password is made and shown once on the console.

---

## ✨ Features
- **High-Resolution Synthesis**: Upscale images from 64x64 → 512x512 using a refiner network.
- **Role-Based Access Control**:
  - **Admins**: Manage users, roles, and permissions.
  - **Data Scientists**: Trigger training and evaluate models.
  - **Users**: Upload images and retrieve enhanced outputs.
- **GAN Architecture**:
  - Two-stage training with Wasserstein loss + gradient penalty.
  - Automatic model versioning and checkpointing.
- **Deployment**:
  - Thread-safe REST API (Flask) with JWT authentication.
  - GPU-optimized inference using mixed precision.
- **Database**: SQLite storage for users, image records, and deployment logs.
- **Monitoring**: TensorBoard integration for loss/FID tracking.

---

## 🛠️ Technical Stack
| Component       | Technologies                                                                 |
|-----------------|------------------------------------------------------------------------------|
| **AI Core**     | PyTorch 1.13.1, CUDA 11.7, Two-stage GAN (`_netG1`, `_netG2`, `_RefinerG`)  |
| **Backend**     | Flask 2.2.3, Flask-JWT-Extended 4.4.4, SQLAlchemy 1.4.45                    |
| **Frontend**    | Tkinter (Admin Panel), HTML/CSS/JS (Web UI)                                 |
| **Training**    | TensorBoard, Multi-threaded DataLoader, Xavier weight initialization        |
| **Deployment**  | Docker-ready, Thread-safe singleton pattern, Prometheus-ready metrics       |

---

📥 Installation

### Prerequisites
- **Python 3.11** (the packages in `requirements.txt` fit only 3.10 and 3.11)  
- **NVIDIA GPU** (Recommended for training) with CUDA 11.7  
- **RAM**: 16GB+ (32GB for large datasets)  

### Steps
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Manognya86/Manognya86-AE-GAN-SRGAN-for-Hi-Res-Image-Synthesis-PyTorch.git
   cd Manognya86-AE-GAN-SRGAN-for-Hi-Res-Image-Synthesis-PyTorch
   ```

2. **Set Up Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize Database**:
   ```bash
   python database.py create
   ```

5. **Configure Environment** (optional):
   The first start creates the keys it needs in a new `.env` file. Set `DATABASE_URL` there to use another database.

6. **Add the Weights** (to enhance images):
   They are not in the repository. The server needs two files in `models/latest/`: `refinerG.pth`, the team's trained weights for `_RefinerG` in `aegan_model.py`, and `RRDB_ESRGAN_x4.pth`, the published weights of [ESRGAN](https://github.com/xinntao/ESRGAN).

---

## 🖥️ Usage

### Start the Backend Server
```bash
python deploy.py
```
*Server runs at `http://localhost:5000`.*

### Interfaces
1. **Web UI**:
   - Access `http://localhost:5000` to upload images and view results.
   - Supported formats: JPEG, PNG, BMP.

2. **Admin Panel (Tkinter)**:
   ```bash
   python frontend.py
   ```
   - Manage users, roles, and permissions.

### Example: Image Enhancement via API
```bash
curl -X POST -H "Authorization: Bearer <JWT_TOKEN>" -F "image=@input.jpg" http://localhost:5000/api/enhance
```
*Returns JSON with `enhanced_image_path`.*

---

## 📡 API Documentation

| Endpoint              | Method | Description                          | Headers                          |
|-----------------------|--------|--------------------------------------|----------------------------------|
| `/api/enhance`        | POST   | Enhance an image                     | `Authorization: Bearer <JWT>`    |
| `/api/train`          | POST   | Start model training                 | Admin/Data Scientist role required |
| `/api/users`          | GET    | List all users                       | Admin role required              |
| `/api/login`          | POST   | Authenticate (returns JWT)           | `{"username": "...", "password": "..."}` |

---

## 🧠 Model Training

### Command
```bash
python train.py --epochs 100 --batch-size 32 --dataset-path ./data --lr 0.0002
```

### Key Arguments
- `--dataset-path`: Folder containing training images (subfolders for classes).
- `--lambda-adv`: Adversarial loss weight (default: `0.1`).
- `--lambda-l1`: L1 loss weight (default: `100`).

### Training Pipeline
1. **Stage 1**: Train `_netG2` and `_netRS` with L1 loss.
2. **Stage 2**: Adversarial training of `_netG1` and `_RefinerG`.
3. **Validation**: FID score thresholding for checkpointing.
---

## 🧪 Validation & Testing
- **Model Metrics**:
  - FID Score < 25 (target).
  - PSNR > 28 dB.
- **Tests**: `python -m pytest tests` checks version 2.
- **Security**:
  - OWASP ZAP scans for JWT/auth vulnerabilities.
  - Penetration tests for RBAC bypass.

---

## 🏗️ Core Models

### Generator Networks
| Model       | Purpose                          | Architecture                              |
|-------------|----------------------------------|-------------------------------------------|
| `_netG1`    | Stage 1 latent space generation | 4-layer ConvTranspose2d + BatchNorm + ReLU|
| `_netG2`    | Stage 2 image synthesis (64x64) | Skip connections for detail preservation  |
| `_RefinerG` | Upscale to 512x512              | 9-layer encoder-decoder with residuals    |

### Discriminator & Utilities
| Model       | Purpose                          | Architecture                              |
|-------------|----------------------------------|-------------------------------------------|
| `_netD1`    | Latent space discrimination      | Spectral normalization + LeakyReLU        |
| `_netRS`    | Real image encoder               | ResNet-18 backbone                        |


## 🚧 Challenges & Solutions

| Challenge                      | Root Cause                          | Solution                                  |
|--------------------------------|-------------------------------------|-------------------------------------------|
| **Training Instability**       | Mode collapse in Stage 2            | Wasserstein loss + gradient penalty       |
| **GPU Memory Overflow**        | Unoptimized RefinerG ops            | Mixed precision + input downsampling      |
| **Race Conditions**            | Global model instance               | Thread-safe singleton with `Lock()`       |
| **JWT Bypass**                 | Missing server-side role validation | Added RBAC decorators in `auth.py`        |
| **Data Loading Bottleneck**    | Sequential PIL loading              | Multi-threaded `DataLoader`               |

---


## 👥 Contributors
| Member                  | Role                                  |
|-------------------------|---------------------------------------|
| Vanshika Sangtani       | Frontend, Use Case Design             |
| Manognya Lokesh Reddy   | GAN Architecture, Training Pipeline   |
| Kavan Kumareshan        | Deployment, Security, API Design      |

---

## 📚 Documentation
- **Key Files**:
  - Model Architecture: `aegan_model.py`, `refiner_model.py`
  - Training: `train.py`
  - API: `deploy.py`, `inference_api.py`
  - Database: `database.py`

---
## 📜 License
MIT License. See [LICENSE](LICENSE) for details. It covers what the team wrote. These files come from other projects, some of them changed, and stay under the terms of their authors: `aegan_model.py`, `refiner_model.py`, `vutils.py`, `calculate_inception_score/`, `calculate_ms_ssim/` and `images/` from [AEGAN](https://github.com/guoyongcs/AEGAN), `esrgan_model.py` from [ESRGAN](https://github.com/xinntao/ESRGAN), and `restore/ddcolor.py` from [DDColor](https://github.com/piddnad/DDColor). The license does not cover the pictures and the video in `static/`.
