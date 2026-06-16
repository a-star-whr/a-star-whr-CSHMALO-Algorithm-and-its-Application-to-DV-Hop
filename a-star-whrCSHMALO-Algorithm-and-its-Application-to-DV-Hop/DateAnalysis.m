% clear all
% mex cec17_func.cpp -DWINDOWS
clear;
clc;
close all;
D=30;
Xmin=-100;
Xmax=100;
VRmin=-10;
VRmax=10;
pop_size=50;
iter_max=100;
%发现迭代次数少时，效果稍微好一点
runs=2;  %表示运行次数

fhd=str2func('cec17_func');
Total_record=zeros(30,12);  %如果要修改的话可以改第二个参数，表示要比较的算法的数目
Finally_record=zeros(60,12);
fbest=zeros(12,runs);  %10表示参与比较的算法个数一共是10个
% 迭代曲线也需要求平均
T_cg1=zeros(runs,iter_max);T_cg2=zeros(runs,iter_max);T_cg3=zeros(runs,iter_max);
T_cg4=zeros(runs,iter_max);T_cg5=zeros(runs,iter_max);T_cg6=zeros(runs,iter_max);
T_cg7=zeros(runs,iter_max);T_cg8=zeros(runs,iter_max);T_cg9=zeros(runs,iter_max);
T_cg10=zeros(runs,iter_max);T_cg11=zeros(runs,iter_max);T_Evaluation_curve=zeros(30016,runs);
T_cg12=zeros(runs,iter_max);
for i=3
    func_num=i;
    for j=1:runs
%         i,j,
%         [gbest,gbestval,~]= my_new(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         xbest(j,:)=gbest;
%         fbest(1,j)=gbestval;
        %-------------------------------------------
%         [gbest,gbestval,~]=my_new_version4(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(2,j)=gbestval;
        
        %--------------------------------------------
%         [gbest,gbestval,d0_re]=my_new_version3(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(1,j)=gbestval;
        %--------------------------------------------
%         tic;
        [gbest,gbestval,cg1]=my_new_version24 (fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         toc;
%         disp(['MALO运行时间: ',num2str(toc)]);
        fbest(1,j)=gbestval;
        T_cg1(j,:)=cg1;
        %--------------------------------------------
%         [gbest,gbestval,~]=my_new_version13(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(2,j)=gbestval;
%         %--------------------------------------------
%         [gbest,gbestval,~]=my_new_version7(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(4,j)=gbestval;
%         %--------------------------------------------
%         [gbest,gbestval,~]=my_new_version8(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(5,j)=gbestval;
%         
%         %--------------------------------------------
%         [gbest,gbestval,~]=my_new_version9(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(6,j)=gbestval;
%         
%         %--------------------------------------------
%         [gbest,gbestval,~]=my_new_version10(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
%         fbest(7,j)=gbestval;
%         
%         tic;
        [FoodFitness,FoodPosition,cg2]=SSA(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['SSA运行时间: ',num2str(toc)]);
        fbest(2,j)=FoodFitness;
        T_cg2(j,:)=cg2;
        %---------------------------------------------
%         tic;
        [Destination_fitness,Destination_position,cg3]=SCA(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['SCA运行时间: ',num2str(toc)]);
        fbest(3,j)=Destination_fitness;
        T_cg3(j,:)=cg3;
        %---------------------------------------------
%         tic;
        [Destination_fitness,Destination_position,cg4]= PSO(fhd,D,pop_size,iter_max,VRmin,VRmax,Xmin,Xmax,func_num);
%         toc;
%         disp(['PSO运行时间: ',num2str(toc)]);
        fbest(4,j)=Destination_fitness;
        T_cg4(j,:)=cg4;
        %---------------------------------------------
%         tic;
        [Alpha_score,Alpha_pos,cg5]=GWO(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['GWO运行时间: ',num2str(toc)]);
        fbest(5,j)=Alpha_score;
        T_cg5(j,:)=cg5;
        %----------------------------------------------
%         tic;
        [bestPositions,fitnessbest,cg6]=BA(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['BA运行时间: ',num2str(toc)]);
        fbest(6,j)=fitnessbest;
        T_cg6(j,:)=cg6;
        %------------------------------------
%         tic;
        [BestCost, BestSolution,cg7] =GA(fhd,pop_size, iter_max, D, func_num);
%         toc;
%         disp(['GA运行时间: ',num2str(toc)]);
        fbest(7,j)=BestCost;
        T_cg7(j,:)=cg7;
        %----------------------------------------
%         tic;
        [Male_score,Male_pos,cg8]=GJO(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['GJO运行时间: ',num2str(toc)]);
        fbest(8,j)=Male_score;
        T_cg8(j,:)=cg8;

        %---------------------------------------
%         tic;
        [Best_score,Best_pos,cg9]=TA(fhd,pop_size,iter_max,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['TA运行时间: ',num2str(toc)]);
        fbest(9,j)=Best_score;
        T_cg9(j,:)=cg9;

        [Gbest,Fit_min,cg10]= PEO_12_6_func(fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
        fbest(10,j)=Fit_min;
        T_cg10(j,:)=cg10;

        %-----------------------------------------
%         tic;
        [Leader_score,Leader_pos,~,Evaluation_curve] = POnew(fhd,7,50*600,Xmin,Xmax,D,func_num);
%         toc;
%         disp(['PO运行时间: ',num2str(toc)]);
        fbest(11,j)=Leader_score;
        T_Evaluation_curve(:,j)=Evaluation_curve;
        
        [gbest1,gbestval1,cg12]=my_new_version18 (fhd,D,pop_size,iter_max,Xmin,Xmax,func_num);
        fbest(12,j)=gbestval1;
        T_cg12(j,:)=cg12;


    end
    %% 保存到文件中
    f_mean=(mean(fbest,2))';  %默认是对所有列求平均,这样改成对行求均值，然后再进行转置
    f_std = (std(fbest,0,2))'; %计算每一行的标准差
    Total_record(i,:) = f_mean;
    Finally_record(2*i-1,:)=f_mean;
    Finally_record(2*i,:)=f_std;
    % 保存图片
    % 需要先处理PO的评估次数
   
%     for ii=1:600
%         if ii<600 %ii表示迭代次数
%             T_cg11(:,ii)=T_Evaluation_curve(ii*50,:)';
%         else
%             T_cg11(:,ii)=T_Evaluation_curve(end,:)';
%         end
%     end
%     % 需要处理迭代曲线
%     t=1:600;
%     t=t.*50;
%     figure(i);
%     R_cg1=mean(T_cg1);R_cg2=mean(T_cg2);R_cg3=mean(T_cg3);R_cg4=mean(T_cg4);R_cg5=mean(T_cg5);R_cg6=mean(T_cg6);R_cg7=mean(T_cg7);
%     R_cg8=mean(T_cg8);R_cg9=mean(T_cg9);
%     R_cg10=mean(T_cg10);
%     R_cg11=mean(T_cg11); %对每一列求平均，就可以得到平均的迭代曲线、
%     %为了让曲线更明显，所以减去最小值，再乘上log
%     R_cg1=log((R_cg1-i*100)); R_cg2=log((R_cg2-i*100));R_cg3=log((R_cg3-i*100));R_cg4=log((R_cg4-i*100));
%     R_cg5=log((R_cg5-i*100));R_cg6=log((R_cg6-i*100));R_cg7=log((R_cg7-i*100)); R_cg8=log((R_cg8-i*100));
%     R_cg9=log((R_cg9-i*100));
%     R_cg10=log((R_cg10-i*100));
%     R_cg11=log((R_cg11-i*100)); 
% 
%     plot(t,R_cg1,'r-','Linewidth',1.5); hold on;
%     plot(t,R_cg2,'b-','Linewidth',1.5); hold on;
%     plot(t,R_cg3,'-','Color',sixteen2ten('#2F4F4F')/255,'Linewidth',1.5); hold on;  %SCA
%     plot(t,R_cg4,'-','Color',sixteen2ten('#3CB371')/255,'Linewidth',1.5); hold on;   % PSO
%     plot(t,R_cg5,'k-','Linewidth',1.5); hold on;
%     plot(t,R_cg6,'g-','Linewidth',1.5); hold on;
%     plot(t,R_cg7,'-','Color',sixteen2ten('#FFD700')/255,'Linewidth',1.5); hold on;
%     plot(t,R_cg8,'-','Color',sixteen2ten('#B22222')/255,'Linewidth',1.5); hold on; %GJO
%     plot(t,R_cg9,'-','Color',sixteen2ten('#9400D3')/255,'Linewidth',1.5); hold on; %TA
%     plot(t,R_cg10,'c-','Linewidth',1.5); hold on;  %PPE
%     plot(t,R_cg11,'-','Color',sixteen2ten('#FFA500')/255,'Linewidth',1.5); hold on; %PO
%     cds=[R_cg1;R_cg2;R_cg3;R_cg4;R_cg5;R_cg6;R_cg7;R_cg8;R_cg9;R_cg10;R_cg11];
%     s=strcat(num2str(i),'.csv'); csvwrite(s,cds);%保留每一个函数的迭代曲线
%     ylabel('Log(f-f0)');
%     xlabel('Function evaluations');
%     legend('MALO','SSA','SCA','PSO','GWO','BA','GA','GJO','TA','PPE','PO');
%     saveas(gca,num2str(i),'fig');
%     close(gcf);
%     close;
    
end

csvwrite('FinallyD=100.csv',Finally_record);
csvwrite('Test_Total_recordD=100.csv',Total_record);