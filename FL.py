import torch
import DL_model
import DL_model_batch
import sys
import torch.nn as nn
import MyGan as Gan
import os
from torch.utils.data import TensorDataset, DataLoader
import wandb
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import torch.optim as optim
import numpy as np
from tqdm import tqdm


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


'''Client'''
class client():
    def __init__(self, cid, config, trainloader, testloader,device):
       self.cid=cid
       self.trainset=trainloader.to(device) #tensor
       self.device=device
       # self.testset=testloader.to(device) #tensor
       self.labels = torch.unique(self.trainset[:,:1].squeeze())
       self.Gan=Gan.CGAN(config,device)
       if config["batch_norm"]==True:
           self.model=DL_model_batch.Net(config.Dropout_rate,device,config).to(device)   
       else:
           self.model=DL_model.Net(config.Dropout_rate,device,config).to(device)
       self.model_config=config
       self.config=config
       
    def update_model(self,params):
        self.model.load_parameters(params)

    def update_Gan(self,params):
        self.Gan.load_parameters(params)
        
    def Gan_fit(self):
        X=self.trainset[:,1:].float()
        y=self.trainset[:,:1]
        y=y.squeeze().tolist()
        y=torch.tensor(y).long()
        dataset=TensorDataset(X,y)
        dataloader=DataLoader(dataset, batch_size=self.Gan.batch_size)
        hist=self.Gan.train(dataloader)
        for G_loss in hist['G_loss']:
            wandb.log({f"client {self.cid}/ G_loss":G_loss})
        for D_loss in hist['D_loss']:
            wandb.log({f"client {self.cid}/ D_loss":D_loss})    

    def scaffold_fit_M(self,data, control_variate, global_control_variate, criterion, local_prev_grads, beta, round=""):
        if len(data)!=0:
            X=data[:,1:].float()
            y=data[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        else:
            X=self.trainset[:,1:].float()
            y=self.trainset[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        dataset=TensorDataset(X,y)
        train_loader=DataLoader(dataset, batch_size=self.config.batch_size)
        
        optimizer = optim.RMSprop(self.model.parameters(), lr=self.model_config.learning_rate, alpha=0.9)
        # Lịch sử huấn luyện
        history = {'loss': [], 'accuracy': []}
        total_batches = len(train_loader) * self.model_config.epochs
        batch_iterator = tqdm(total=total_batches, desc="Training Progress")
        for epoch in range(self.model_config.epochs):
            running_accuracy = 0.0
            running_loss = 0.0

            for batch_idx, (X, y) in enumerate(train_loader):
                y = y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(X.float()).to(self.device)
                loss, accuracy = self.model.Quick_evaluate(outputs, y.long(), criterion)
                running_loss += loss.item()
                running_accuracy += accuracy
                history['loss'].append(loss.item())
                history['accuracy'].append(accuracy)
                loss.backward()
                
                for param, c_var, global_c_var, prev_g in zip(self.model.parameters(), control_variate, global_control_variate, local_prev_grads):
                    # Tính gradient với momentum
                    param.grad.data += c_var - global_c_var
                    prev_g.data = beta * prev_g.data + (1 - beta) * param.grad.data
                    param.grad.data = prev_g.data

                optimizer.step()
                
                batch_iterator.update(1)
                batch_iterator.set_postfix(epoch=epoch+1, loss=loss.item(), accuracy=accuracy)
            epoch_loss = running_loss / len(train_loader)
            epoch_accuracy = running_accuracy / len(train_loader)
        batch_iterator.close()
    def scaffold_fit(self,data,control_variate, global_control_variate, criterion,round=""):
        if len(data)!=0:
            X=data[:,1:].float()
            y=data[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        else:
            X=self.trainset[:,1:].float()
            y=self.trainset[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        dataset=TensorDataset(X,y)
        train_loader=DataLoader(dataset, batch_size=self.config.batch_size)
        
        optimizer = optim.RMSprop(self.model.parameters(), lr=self.model_config.learning_rate, alpha=0.9)
        # Lịch sử huấn luyện
        history = {'loss': [], 'accuracy': []}
        total_batches = len(train_loader) * self.model_config.epochs
        batch_iterator = tqdm(total=total_batches, desc="Training Progress")
        for epoch in range(self.model_config.epochs):
            running_accuracy = 0.0
            running_loss = 0.0

            for batch_idx, (X, y) in enumerate(train_loader):
                y = y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(X.float()).to(self.device)
                loss, accuracy = self.model.Quick_evaluate(outputs, y.long(), criterion)
                running_loss += loss.item()
                running_accuracy += accuracy
                history['loss'].append(loss.item())
                history['accuracy'].append(accuracy)
                loss.backward()
                for param, c_var, global_c_var in zip(self.model.parameters(), control_variate, global_control_variate):
                    param.grad.data += c_var - global_c_var
                optimizer.step()
                batch_iterator.update(1)
                batch_iterator.set_postfix(epoch=epoch+1, loss=loss.item(), accuracy=accuracy)
            epoch_loss = running_loss / len(train_loader)
            epoch_accuracy = running_accuracy / len(train_loader)
        batch_iterator.close()
        
    def model_fit(self,data,criterion, round=""):
        if len(data)!=0:
            X=data[:,1:].float()
            y=data[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        else:
            X=self.trainset[:,1:].float()
            y=self.trainset[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        dataset=TensorDataset(X,y)
        dataloader=DataLoader(dataset, batch_size=self.config.batch_size)
        his=self.model.fit(dataloader,self.model_config.learning_rate,criterion,self.model_config.epochs,f"client {self.cid}",f"round {round}" )
        # for loss in his["loss"]:
        #     wandb.log({f"client {self.cid}/model_loss": loss})
        # wandb.log({f"test_local_model_{self.cid}":his["loss"][-1]})
        #model classify fit
        return his
    def get_parameters(self):
        D_parameters,G_parameters=self.Gan.get_parameters()
        M_parameters=self.model.get_parameters()
        return M_parameters,D_parameters, G_parameters
    def evaluate(self,X,y,criterion):
        y=y.squeeze()
        y=y.long()
        loss, accuracy, precision,  recall, f1, mcc=self.model.evaluate(X,y,criterion)
        # wandb.log({f"client {self.cid}/model_accuracy":accuracy })
        return loss, accuracy, precision,  recall, f1, mcc
    def Gen_synthetic(self,required):
        required=required.squeeze()
        print(f"generating {len(required)} synthetic data")
        # wandb.log({"quantity_of_syntheticData": len(required)})
        return self.Gan.sample(required,len(required))
    def Gen_fake(self,n_samples):
        y=torch.randint(0, 8, (n_samples,))
        y=y.squeeze().to(self.device)
        # wandb.log({"quantity_of_syntheticData":n_samples})
        return self.Gan.sample(y,n_samples)



def fn_client(cid,config, trainloader, testloader,device)->client:
    return client(cid, config, trainloader, testloader,device)


'''server'''
class server():
    def __init__(self,config, trainloader,testloader,device):
       self.trainset= trainloader.to(device)#tensor
       self.testset= testloader.to(device) #tensor
       self.Gan=Gan.CGAN(config,device)
       if config["batch_norm"]==True:
           self.model=DL_model_batch.Net(config.Dropout_rate,device,config).to(device)   
       else:
           self.model=DL_model.Net(config.Dropout_rate,device,config).to(device)
       self.model_config=config
       self.device=device
       self.config=config
    def update_model(self,params):
        self.model.load_parameters(params)
    def update_Gan(self,params):
        self.Gan.load_parameters(params)
    def Gan_freedata_fit(self,criterion,round="0"):
        his=self.Gan.freedata_train(self.model,criterion,round,"server_generator")
        for loss in his["loss"]:
            wandb.log({"server/Generator_loss":loss})
        for accuracy in his["accuracy"]:
            wandb.log({"server/Generator_accuracy":accuracy})     
        #code Generator fit data
    def model_fit(self,data,criterion):
        if len(data)!=0:
            X=data[:,1:].float()
            y=data[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        else:
            X=self.trainset[:,1:].float()
            y=self.trainset[:,:1]
            y=y.squeeze().tolist()
            y=torch.tensor(y).long()
        dataset=TensorDataset(X,y)
        dataloader=DataLoader(dataset, batch_size=self.config.batch_size)
        his=self.model.fit(dataloader,self.model_config.learning_rate,criterion,self.model_config.epochs, " ","server_DeepLearningModel")
        # for loss in his["loss"]:
        #     wandb.log({f"server/model_loss": loss})
        # for accuracy in his["accuracy"]:
        #     wandb.log({f"server/model_accuracy": accuracy})
        return his
    def get_parameters(self):
        D_parameters,G_parameters=self.Gan.get_parameters()
        M_parameters=self.model.get_parameters()
        return M_parameters,D_parameters, G_parameters
    def get_AUC(self):
        X=self.testset[:,1:].float().to(self.device)
        y=self.testset[:,:1].to(self.device)
        y=y.squeeze().tolist()
        y=torch.tensor(y).long()
        auc=self.model.AUC_score(X,y)
        return auc
    def evaluate(self,criterion):
        X=self.testset[:,1:].float().to(self.device)
        y=self.testset[:,:1].to(self.device)
        y=y.squeeze().tolist()
        y=torch.tensor(y).long()
        loss, accuracy, precision,  recall, f1, mcc=self.model.evaluate(X,y,criterion)
        return loss, accuracy, precision,  recall, f1, mcc
    def Gen_synthetic(self,required):
        required=required.squeeze()
        print(f"generating {len(required)} synthetic data")
        # wandb.log({"quantity_of_syntheticData": len(required)})
        return self.Gan.sample(required,len(required))
    def Gen_fake(self,n_samples):
        y=torch.randint(0, 8, (n_samples,))
        y=y.squeeze().to(self.device)
        # wandb.log({"quantity_of_syntheticData":n_samples})
        return self.Gan.sample(y,n_samples)


'''Frame work'''
class Federated_Learning():
    def __init__(self,config, trainloaders, testloaders, serverdata, testdata,device ):
        self.server=server(config, serverdata, testdata,device)
        self.testset=testdata.to(device)
        self.clients=[]
        self.n_clients=config.n_clients
        for i in range(self.n_clients):
            cl=fn_client(i,config, trainloaders[i], testloaders[i],device)
            self.clients.append(cl)
        self.criterion=torch.nn.CrossEntropyLoss()
        # self.criterion=FocalLoss()
        self.device=device
        self.synthetic_start_round=config.synthetic_start_round
        self.num_fake=config.n_each_label
        self.best_model=DL_model.Net(config.Dropout_rate,device,config).to(device)
        self.best=0.00
        self.learning_rate=config.learning_rate
        self.random_client_mode=config.random_client
        self.config=config
    def save_best(self, total):
        if total> self.best:
            self.best=total
            self.best_model=self.server.model
    def client_M_update(self):
        M_params=self.server.model.get_parameters()
        for i in range(self.n_clients):
            self.clients[i].update_model(M_params)
    def server_M_update(self):
        params=self.clients[0].model.get_parameters()
        for i in range(len(params)):
            # for k in range(1,self.n_clients):
            for k in range(1,self.n_clients):
                params[i]=params[i]+self.clients[k].model.get_parameters()[i]
            params[i]=params[i]/self.n_clients
        self.server.update_model(params)
        print("finished AVG model")

    def server_M_update_base(self,list_weight):
        params=self.clients[0].model.get_parameters()
        sum=np.sum(list_weight)
        for i in range(len(params)):
            # for k in range(1,self.n_clients):
            for k in range(1,self.n_clients):
                params[i]=params[i]+(self.clients[k].model.get_parameters()[i]*list_weight[k])
            params[i]=params[i]/sum
                
        self.server.update_model(params)
        print("finished AVG model_base")

    def update_control_variate(self,model, global_model, control_variate, learning_rate):
        for param, global_param, c_var in zip(model.parameters(), global_model.parameters(), control_variate):
            c_var.data = c_var.data + learning_rate * (param.data - global_param.data)
    def Fed_scaffold_M(self,rounds,beta):
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)

        global_control_variate = [torch.zeros_like(param) for param in self.server.model.parameters()]
        prev_grads = [torch.zeros_like(param) for param in self.server.model.parameters()]
        
        for round in range(rounds):
            self.client_M_update()
            for i in range(self.n_clients):
                print(f"processing client {i}")
                
                control_variate = [torch.zeros_like(param) for param in self.clients[i].model.parameters()]
                local_prev_grads = [torch.zeros_like(param) for param in self.clients[i].model.parameters()]
                
                fit_data=self.clients[i].trainset.to(self.device)
                self.clients[i].scaffold_fit_M(fit_data, control_variate, global_control_variate, self.criterion, local_prev_grads, beta, round)

                self.update_control_variate(self.clients[i].model, self.server.model , control_variate, self.learning_rate)

            
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            auc=self.server.get_AUC()
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
        return accuracy_hist

    
    
    def Fed_scaffold(self,rounds):
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)

        global_control_variate = [torch.zeros_like(param) for param in self.server.model.parameters()]
        global_model_state = {key: val.clone() for key, val in self.server.model.state_dict().items()}
        
        for round in range(rounds):
            self.client_M_update()
            for i in range(self.n_clients):
                print(f"processing client {i}")
                
                control_variate = [torch.zeros_like(param) for param in self.clients[i].model.parameters()]
                
                fit_data=self.clients[i].trainset.to(self.device)
                self.clients[i].scaffold_fit(fit_data, control_variate, global_control_variate, self.criterion, round)

                self.update_control_variate(self.clients[i].model, self.server.model , control_variate, self.learning_rate)

            
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            auc=self.server.get_AUC()
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
        return accuracy_hist
    
    def normal_FL(self,rounds):
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        
        for round in range(rounds):
            self.client_M_update()
            selected_clients=torch.arange(self.n_clients)
            if self.random_client_mode>0:
                selected_clients = torch.randperm(self.n_clients)[:self.random_client_mode]
            for i in selected_clients:
                print(f"processing client {i}")
                fit_data=self.clients[i].trainset.to(self.device)
                self.clients[i].model_fit(fit_data,self.criterion,round)
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            auc=self.server.get_AUC()
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
        return accuracy_hist



    def FEDADMM_simulation(self,rounds):
        history = {'loss': [], 'accuracy': []}
        rho=0.1
        dual_var = [[torch.zeros_like(param) for param in self.server.model.parameters()] for _ in range(self.n_clients)]
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        for round in range(rounds):
            server_params=self.server.model.parameters()
            self.client_M_update()
            for i in range(self.n_clients):
                print(f"processing client {i}")
                fit_data=self.clients[i].trainset.to(self.device)
                X=fit_data[:,1:].float()
                y=fit_data[:,:1]
                y=y.squeeze().tolist()
                y=torch.tensor(y).long()
                dataset=TensorDataset(X,y)
                dataloader=DataLoader(dataset, batch_size=128)
                optimizer = optim.RMSprop(self.clients[i].model.parameters(), lr=0.0001, alpha=0.9)
                for epoch in range(5):
                    for batch_idx, (X, y) in enumerate(dataloader):
                        client_params=self.clients[i].model.parameters()
                        y=y.to(self.device)
                        optimizer.zero_grad()
                        outputs = self.clients[i].model(X.float()).to(self.device)
                        loss,accuracy=self.clients[i].model.Quick_evaluate(outputs,y.long(),self.criterion)
                        for cli in client_params:
                            cli.requires_grad
                        for ser in server_params:
                            ser.detach
                        total_norm = sum(torch.norm(cli-ser)**2 for cli,ser in zip(client_params,server_params))
                        dual_var_sum = sum(torch.sum(dual * (cli-ser)) for dual, cli,ser in zip(dual_var[i], client_params,server_params))
                        loss = loss + (rho / 2) * total_norm + dual_var_sum
                        loss=loss.sum()
                        loss.backward(retain_graph=True)
                        history['loss'].append(loss.item())
                        history['accuracy'].append(accuracy)
                        loss.backward()
                        optimizer.step()
                    print("done")
                with torch.no_grad():
                    for dual, cli,ser in zip(dual_var[i], client_params,server_params):
                        dual = dual + rho * (cli - ser)      
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            auc=self.server.get_AUC()
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        return accuracy_hist
    def free_data_simulation_v5(self,rounds):
        #Gan chỉ tham gia khi đạt được accuracy
        print(f"initial setup for freedata version 3 training")
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        round_fake_data=torch.empty(1, 29).to(self.device)
        for round in range(rounds):
            self.client_M_update()
            print(f"completed to synchronized server parameters to all clients")
            if accuracy_hist[-1]>self.target_acc:
                print(f"starting training for generator")
                self.server.Gan_freedata_fit(self.criterion,round)
            for i in range(self.n_clients):
                fit_data=self.clients[i].trainset.to(self.device)
                if accuracy_hist[-1]>self.target_acc:
                    full_range = list(range(8))
                    value_list = [x.item() for x in list(self.clients[i].labels)]
                    missing_values = [x for x in full_range if x not in value_list]
                    tensor_fake=torch.tensor(missing_values)
                    tensor_fake=tensor_fake.repeat(1,self.num_fake)
                    print(tensor_fake)
                    tensor_fake=tensor_fake.long().to(self.device)
                    f=self.server.Gen_synthetic(tensor_fake)
                    f=f.detach()
                    fit_data=torch.cat((self.clients[i].trainset,f),dim=0).to(self.device)
                    num_elements = fit_data.size(0)
                    # Tạo một permutated index ngẫu nhiên
                    permutated_indices = torch.randperm(num_elements)
                    # Sử dụng permutated index để tráo đổi tensor
                    fit_data = fit_data[permutated_indices]
                print(f"processing client {i}")
                fit_data=fit_data.detach()
                self.clients[i].model_fit(fit_data,self.criterion,round)
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            auc=self.server.get_AUC()
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            accuracy_hist.to_csv("Huy/fine/Output /V4/accuracy/hist.csv")
        return accuracy_hist
    def free_data_simulation_v4(self,rounds):
        #Gan chỉ tham gia khi chuẩn bị đánh giá
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        auc=self.server.get_AUC()
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        round_fake_data=torch.empty(1, 29).to(self.device)
        for round in range(rounds):
            self.client_M_update()
            print(f"completed to synchronized server parameters to all clients")
            if round> self.synthetic_start_round-1:
                print(f"starting training for generator")
                self.server.Gan_freedata_fit(self.criterion,round)
            for i in range(self.n_clients):
                fit_data=self.clients[i].trainset.to(self.device)
                if round> self.synthetic_start_round-1:
                    full_range = list(range(self.config.n_classes))
                    value_list = [x.item() for x in list(self.clients[i].labels)]
                    missing_values = [x for x in full_range if x not in value_list]
                    tensor_fake=torch.tensor(missing_values)
                    tensor_fake=tensor_fake.repeat(1,self.num_fake)
                    print(tensor_fake)
                    tensor_fake=tensor_fake.long().to(self.device)
                    f=self.server.Gen_synthetic(tensor_fake)
                    f=f.detach()
                    fit_data=torch.cat((self.clients[i].trainset,f),dim=0).to(self.device)
                    num_elements = fit_data.size(0)

                    # Tạo một permutated index ngẫu nhiên
                    permutated_indices = torch.randperm(num_elements)
                    
                    # Sử dụng permutated index để tráo đổi tensor
                    fit_data = fit_data[permutated_indices]
                print(f"processing client {i}")
                fit_data=fit_data.detach()
                self.clients[i].model_fit(fit_data,self.criterion,round)
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            self.save_best(accuracy)
            auc=self.server.get_AUC()
            accuracy_hist.append(accuracy)
            auc=self.server.get_AUC()
            max_accuracy=max(accuracy_hist)
            log_wandb(round+1,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
        return accuracy_hist
    def Gan_for_all_clients(self,rounds):
        print(f"initial setup for training")
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        # print("starting training gan ")
        # for i in range(self.n_clients):
        #     self.clients[i].Gan_fit()
        for round in range(rounds):
            accuracy=0
            if round<10:
                self.client_M_update()
                selected_clients=torch.arange(self.n_clients)
                if self.random_client_mode>0:
                    selected_clients = torch.randperm(self.n_clients)[:self.random_client_mode]
                for i in selected_clients:
                    print(f"processing client {i}")
                    fit_data=self.clients[i].trainset.to(self.device)
                    self.clients[i].model_fit(fit_data,self.criterion,round)
                self.server_M_update()
                loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
                auc=self.server.get_AUC()
            else:
                if round==10:
                    print("starting training gan ")
                    for i in range(self.n_clients):
                        self.clients[i].Gan_fit()
                synthetic_data=torch.empty(1, 29).to(self.device)
                for i in range(self.n_clients):
                    self.client_M_update()
                    required=torch.tensor(self.clients[i].labels)
                    required=required.repeat(1,500)
                    required=required.long().to(self.device)
                    f=self.clients[i].Gen_synthetic(required)
                    f=f.detach()
                    synthetic_data=torch.cat((synthetic_data,f),dim=0).to(self.device)
                    self.clients[i].model_fit(self.clients[i].trainset,self.criterion,round)
                self.server_M_update()
                fiting_data=synthetic_data
                num_elements = fiting_data.size(0)
                permutated_indices = torch.randperm(num_elements)
                fiting_data = fiting_data[permutated_indices]
                self.server.model_fit(fiting_data,self.criterion)
                loss, accuracy, precision,recall, f1, mcc=self.server.evaluate(self.criterion)
                self.save_best(accuracy)
                accuracy_hist.append(accuracy)
                auc=self.server.get_AUC()
            max_accuracy=max(accuracy_hist)
            log_wandb(round,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
    
    def dataSharing_simulation(self,rounds):
        accuracy_hist=[]
        accuracy_hist=[]
        print(f"initial setup for free data training")
        loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
        print(f"----------initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc=self.server.get_AUC()
        max_accuracy=max(accuracy_hist)
        log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
        a=0.03
        for round in range(rounds):
            self.client_M_update()
            for i in range(self.n_clients):
                print(f"processing client {i}")
                _,share=train_test_split(self.server.trainset,test_size=a)
                fit_data=torch.cat((self.clients[i].trainset,share),dim=0).to(self.device)
                num_elements = fit_data.size(0)

                    # Tạo một permutated index ngẫu nhiên
                permutated_indices = torch.randperm(num_elements)
                    
                    # Sử dụng permutated index để tráo đổi tensor
                fit_data = fit_data[permutated_indices]
                self.clients[i].model_fit(fit_data,self.criterion,round)
            self.server_M_update()
            loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            auc=self.server.get_AUC()
            max_accuracy=max(accuracy_hist)
            log_wandb(round,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
            print(f"round {round} accuracy for server: {accuracy} mcc {mcc}")
        return accuracy_hist

    # def FEDBS_simulation(self,rounds):
    #     accuracy_hist=[]
    #     hist_round=np.zeros(self.n_clients)
    #     print(f"initial setup for free data training")
    #     loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
    #     print(f"----------initial accuracy {accuracy} ----------")
    #     accuracy_hist.append(accuracy)
    #     auc=self.server.get_AUC()
    #     max_accuracy=max(accuracy_hist)
    #     log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
    #     for round in range(rounds):
    #         self.client_M_update()
    #         for i in range(self.n_clients):
    #             print(f"processing client {i}")
    #             fit_data=self.clients[i].trainset.to(self.device)
    #             hist=self.clients[i].model_fit(fit_data,self.criterion,round)
    #             hist_round[i]=hist["loss"][-1]
    #         sum=np.sum(hist_round)
    #         for i in range(len(hist_round)):
    #             hist_round[i]=(sum-hist_round[i])/sum
    #         print(hist_round)
    #         self.server_M_update_base(hist_round)
    #         loss, accuracy, precision,  recall, f1, mcc=self.server.evaluate(self.criterion)
    #         self.save_best(accuracy)
    #         accuracy_hist.append(accuracy)
    #         auc=self.server.get_AUC()
    #         max_accuracy=max(accuracy_hist)
    #         log_wandb(0,auc, max_accuracy, accuracy, precision, recall, f1, mcc)
    #         return accuracy_hist
    def FEDBS_simulation(self, rounds, epsilon=0.1, stable_rounds=5):
        accuracy_hist = []
        stable_counter = 0
        previous_loss = float('inf')
        use_fedprox = False
    
        # Initial evaluation
        print(f"Initial setup for free data training")
        loss, accuracy, precision, recall, f1, mcc = self.server.evaluate(self.criterion)
        print(f"----------Initial accuracy {accuracy} ----------")
        accuracy_hist.append(accuracy)
        auc = self.server.get_AUC()
        max_accuracy = max(accuracy_hist)
        log_wandb(0, auc, max_accuracy, accuracy, precision, recall, f1, mcc)
    
        for round in range(rounds):
            self.client_M_update()
            hist_round = np.zeros(self.n_clients)
            for i in range(self.n_clients):
                print(f"Processing client {i}")
                fit_data = self.clients[i].trainset.to(self.device)
                hist = self.clients[i].model_fit(fit_data, self.criterion, round)
                hist_round[i] = hist["loss"][-1]
    
            # Weight update logic based on convergence
            if use_fedprox or np.std(hist_round) <= epsilon and stable_counter >= stable_rounds:
                use_fedprox = True
                hist_round[:] = 1 / self.n_clients  # Equal weighting
            else:
                sum = np.sum(hist_round)
                hist_round = (sum - hist_round) / sum
    
            if np.abs(previous_loss - np.mean(hist_round)) < epsilon:
                stable_counter += 1
            else:
                stable_counter = 0
            previous_loss = np.mean(hist_round)
    
            self.server_M_update_base(hist_round)
            loss, accuracy, precision, recall, f1, mcc = self.server.evaluate(self.criterion)
            self.save_best(accuracy)
            accuracy_hist.append(accuracy)
            auc = self.server.get_AUC()
            max_accuracy = max(accuracy_hist)
            log_wandb(round + 1, auc, max_accuracy, accuracy, precision, recall, f1, mcc)
    
        return accuracy_hist
    
            
