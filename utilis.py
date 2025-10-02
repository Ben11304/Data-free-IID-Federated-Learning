import pandas as pd 
import FL
import data_work
import torch
from sklearn.model_selection import train_test_split
import wandb
import torch.nn as nn
import os

# folder_path="./"

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)  # p_t
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()

def log_wandb(round,auc, max_accuracy, accuracy, precision, recall, f1, mcc):
    
    wandb.define_metric(f"framework/auc", step_metric="rounds")
    wandb.log({f"framework/auc": auc, "rounds": round})
    
    wandb.define_metric(f"framework/max_accuracy", step_metric="rounds")
    wandb.log({f"framework/max_accuracy": max_accuracy, "rounds": round})
            
    wandb.define_metric(f"framework/server_accuracy", step_metric="rounds")
    wandb.log({f"framework/server_accuracy": accuracy, "rounds":round})
            
    wandb.define_metric(f"framework/server_precision", step_metric="rounds")
    wandb.log({f"framework/server_precision": precision, "rounds":round})
            
    wandb.define_metric(f"framework/server_recall", step_metric="rounds")
    wandb.log({f"framework/server_recall": recall, "rounds":round})
            
    wandb.define_metric(f"framework/server_f1", step_metric="rounds")
    wandb.log({f"framework/server_f1": f1, "rounds":round})

    wandb.define_metric(f"framework/server_mcc", step_metric="rounds")
    wandb.log({f"framework/server_mcc": mcc, "rounds":round})


def log_data(folder_path,dataset,device,num_clients):
    try:
        if dataset=="iotbot-iid":
            data_folder_name="IoT-Bot-DiFL-IID"
            server_data_path = os.path.join(folder_path, f"{data_folder_name}/dataset/server_data.csv")
            server_data = pd.read_csv(server_data_path, index_col=0)
            test_data_path= os.path.join(folder_path, f"{data_folder_name}/dataset/test_data.csv")
            test_data=pd.read_csv(test_data_path, index_col=0)
            
            server_data=torch.tensor(server_data.values).to(device)
            test_data=torch.tensor(test_data.values).to(device)
            trainloaders=[]
            testloaders=[]
            for i in range(num_clients):
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/trainloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                
                trainloaders.append(temp)
                trainloaders[i]=torch.tensor(trainloaders[i].values).to(device)
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/testloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                testloaders.append(temp)
                testloaders[i]=torch.tensor(testloaders[i].values).to(device)
            print(f"number of clients : {len(trainloaders)}")


        
        if dataset=="iotbot-noniid":
            data_folder_name="IoT-Bot-DiFL"
            server_data_path = os.path.join(folder_path, f"{data_folder_name}/dataset/server_data.csv")
            server_data = pd.read_csv(server_data_path, index_col=0)
            test_data_path= os.path.join(folder_path, f"{data_folder_name}/dataset/test_data.csv")
            test_data=pd.read_csv(test_data_path, index_col=0)
            
            server_data=torch.tensor(server_data.values).to(device)
            test_data=torch.tensor(test_data.values).to(device)
            trainloaders=[]
            testloaders=[]
            for i in range(num_clients):
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/trainloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                
                trainloaders.append(temp)
                trainloaders[i]=torch.tensor(trainloaders[i].values).to(device)
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/testloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                testloaders.append(temp)
                testloaders[i]=torch.tensor(testloaders[i].values).to(device)
            print(f"number of clients : {len(trainloaders)}")


        
        if dataset=="iotid20":
            data_folder_name="IoT-ID20-DiFL"
            server_data_path = os.path.join(folder_path, f"{data_folder_name}/dataset/server_data.csv")
            server_data = pd.read_csv(server_data_path, index_col=0)
            test_data_path= os.path.join(folder_path, f"{data_folder_name}/dataset/test_data.csv")
            test_data=pd.read_csv(test_data_path, index_col=0)
            
            server_data=torch.tensor(server_data.values).to(device)
            test_data=torch.tensor(test_data.values).to(device)
            trainloaders=[]
            testloaders=[]
            for i in range(num_clients):
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/trainloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                
                trainloaders.append(temp)
                trainloaders[i]=torch.tensor(trainloaders[i].values).to(device)
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/testloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                testloaders.append(temp)
                testloaders[i]=torch.tensor(testloaders[i].values).to(device)
            print(f"number of clients : {len(trainloaders)}")
        if dataset=="cicids2023":
            data_folder_name="Cic-Ids2023-DiFL"
            server_data_path = os.path.join(folder_path, f"{data_folder_name}/dataset/server_data.csv")
            server_data = pd.read_csv(server_data_path, index_col=0)
            test_data_path= os.path.join(folder_path, f"{data_folder_name}/dataset/test_data.csv")
            test_data=pd.read_csv(test_data_path, index_col=0)
            
            server_data=torch.tensor(server_data.values).to(device)
            test_data=torch.tensor(test_data.values).to(device)
            trainloaders=[]
            testloaders=[]
            for i in range(num_clients):
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/trainloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                
                trainloaders.append(temp)
                trainloaders[i]=torch.tensor(trainloaders[i].values).to(device)
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/testloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                testloaders.append(temp)
                testloaders[i]=torch.tensor(testloaders[i].values).to(device)
            print(f"number of clients : {len(trainloaders)}")
        if dataset=="cicids2017":
            data_folder_name="Cic-Ids2017-DiFL"
            server_data_path = os.path.join(folder_path, f"{data_folder_name}/dataset/server_data.csv")
            server_data = pd.read_csv(server_data_path, index_col=0)
            test_data_path= os.path.join(folder_path, f"{data_folder_name}/dataset/test_data.csv")
            test_data=pd.read_csv(test_data_path, index_col=0)
            
            server_data=torch.tensor(server_data.values).to(device)
            test_data=torch.tensor(test_data.values).to(device)
            trainloaders=[]
            testloaders=[]
            for i in range(num_clients):
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/trainloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                
                trainloaders.append(temp)
                trainloaders[i]=torch.tensor(trainloaders[i].values).to(device)
                temp_path=os.path.join(folder_path, f"{data_folder_name}/dataset/testloader_{i}.csv")
                temp=pd.read_csv(temp_path, index_col=0)
                testloaders.append(temp)
                testloaders[i]=torch.tensor(testloaders[i].values).to(device)
            print(f"number of clients : {len(trainloaders)}")
    except Exception as e:
        print(f"dataset {dataset} not found {e} !")
    return server_data, test_data, trainloaders, testloaders

def main(config,frame_work,dataset,device,log_project,rounds=15):
    num_clients=config["n_clients"]
    folder_path=config["folder_path"]
    server_data, test_data, trainloaders, testloaders= log_data(folder_path,dataset,device, num_clients)
    num_classes=int(max(test_data[:,0]).item()+1)
    num_features=int(len(test_data[0])-1)
    config["n_features"]=num_features
    config["n_classes"]=num_classes
    with wandb.init(project=log_project, name=frame_work, config=config):
        conf=wandb.config
        ser_test=FL.Federated_Learning(conf,trainloaders,testloaders,server_data,test_data,device)
        try: 
            if frame_work== "Gan-V4":
                ac=ser_test.free_data_simulation_v4(rounds)
            elif frame_work=="Normal":
                ac=ser_test.normal_FL(rounds)
            elif frame_work=="dataSharing":
                ac=ser_test.dataSharing_simulation(rounds)
            elif frame_work == "FedScaffold":
                ac=ser_test.Fed_scaffold(rounds)
            elif frame_work == "FedScaffold-M":
                ac=ser_test.Fed_scaffold_M(rounds,0.9)
            elif frame_work== "GAC":
                ac=ser_test.Gan_for_all_clients(rounds)
            elif frame_work=="FedBS":
                ac=ser_test.FEDBS_simulation(rounds)
            elif frame_work=="FedAdmm":
                ac=ser_test.FEDADMM_simulation(rounds)
        except Exception as e:
            print(f"framework invalid: {e}")
        wandb.finish()