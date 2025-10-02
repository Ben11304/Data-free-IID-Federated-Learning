
# DiFL: Data-free IID Federated Learning

## 🧠 Description

**DiFL** (Data-free IID Federated Learning) is an innovative federated learning framework designed to address the issue of **non-independent and identically distributed (non-IID)** data in **Internet of Things (IoT) intrusion detection systems**.  
By leveraging a **data-free generative model**, DiFL creates **balanced synthetic datasets** that enable the global model to generalize effectively across diverse client data distributions, enhancing both **performance** and **robustness**.

---

## 📂 Datasets

DiFL utilizes the following datasets (hosted on Hugging Face):

- [IoT-ID20-DiFL](https://huggingface.co/datasets/Ben11304/IoT-ID20-DiFL)
- [IoT-Bot-DiFL](https://huggingface.co/datasets/Ben11304/IoT-Bot-DiFL)
- [IoT-Bot-DiFL-IID](https://huggingface.co/datasets/Ben11304/IoT-Bot-DiFL-IID)
- [Cic-Ids2023-DiFL](https://huggingface.co/datasets/Ben11304/Cic-Ids2023-DiFL)
- [Cic-Ids2017-DiFL](https://huggingface.co/datasets/Ben11304/Cic-Ids2017-DiFL)

👉 Make sure to download these datasets and place them in the correct directory as defined in the configuration.

---

## 📊 Training Monitoring with Weights & Biases (Wandb)

To track and visualize the training process, install [Weights & Biases (Wandb)](https://wandb.ai/).  
Wandb provides real-time insights into:
- Model performance
- Training/validation metrics
- Hyperparameter tuning

```bash
pip install wandb
````

---

## 🚀 Usage

### Step 1: Configure Parameters

Open the file `running/simulation_FL.ipynb` and set up the `config` dictionary with your desired parameters.

```python
import torch

config = {
    "folder_path": "./datasets/",     # Path to dataset directory
    "Gan_epochs": 500,                # GAN training epochs
    "noise_size": 10,                 # Noise vector size
    "lrG": 0.3,                       # Learning rate for generator
    "epochs": 16,                     # Local client training epochs
    "batch_size": 256,               
    "G_batch_size": 10000,           
    "learning_rate": 0.0001,         
    "n_clients": 16,                 
    "criterion": torch.nn.CrossEntropyLoss(),
    "Dropout_rate": 0.1,
    "batch_norm": False,
    "synthetic_start_round": 10,     # Round to begin synthetic data generation
    "n_each_label": 5000,            # Synthetic samples per label
    "random_client": 0               # 0 = all clients participate
}
```

> 📌 Ensure `folder_path` points to the directory containing the downloaded datasets.

---

### Step 2: Run the Simulation

Execute the notebook `running/simulation_FL.ipynb`.
Select the dataset and framework you want to track.

> 🔖 Note: In the code, **DiFL corresponds to "Gan-v4"**.

---

## ⚡ Quick Start

```bash
git clone https://github.com/uit-iec/2021-SE-03-Data-free-IID-Federated-Learning.git
cd 2021-SE-03-Data-free-IID-Federated-Learning
Download datasets to ./datasets/
Open and configure simulation_FL.ipynb
Run the simulation
```

---
