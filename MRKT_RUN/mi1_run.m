


clear all;
close all;
warning off;
global options
    
% Load datasets:
% 7 subjects, each 59*300*200 (channels*points*trails)
root='data\MI1\';
listing=dir([root '*.mat']);

addpath('util');
addpath('lib');
disp(root)
fnum=length(listing);
BCA=zeros(fnum,fnum-1);
ref={'riemann','logeuclid','euclid'};
for tr=1:fnum
    %disp(tr)
    % Single target data
    load([root listing(tr).name])
    Xtr=x; Yt=y+1;
    tes=1:fnum; tes(tr)=[];

    for te=1:fnum-1
        % Single source data
        load([root listing(tes(te)).name])
        Xsr=x; Ys=y+1;
        idsP=Yt==2; idsN=Yt==1;
        
        % Centroid Alignment 
        Cs=centroid_align(Xsr,ref{1});
        Ct=centroid_align(Xtr,ref{1});

        % Logarithmic mapping on aligned covariance matrices
        Xs=logmap(Cs,'MI'); 
        Xt=logmap(Ct,'MI');
    
        [idx, Fs]=Fvalue(Xs', Ys, length(Ys));
        Xs=Fs'; Xt=Xt(idx,:);

        %% 
        options.d = 10;             % subspace bases 
        options.T = 10;              % iterations, default=10
        options.alpha= 0.01;        % the parameter for source discriminability 
        options.beta = 0.1;         % the parameter for target locality, default=0.1
        options.rho = 20;           % the parameter for subspace discrepancy 
        options.clf = 'slda';        % the string for base classifier, 'slda' or 'svm' 
        options.delta = 0.25;  % neighborhood factor
        options.sigma = 1;
        options.K = 1; 
        options.rho1 = 0.05; % Lambda=Dsame-rho1*Ddiff;
        options.r1 = 0.2;%R = X*(r1*M+(1-r1)*Lambda)*X';
        options.r2 = 0.9;%r2*M1;
        options.k = 12;% The number of neighbors
        options.k2 = 0.1;%The selection rate (20% default)
        options.classifier = 0;
        options.mu = 0.9; %M1=mu*M0+(1-mu)*Mc;
        options.gamma=0.5;%   Mc = CMMD_conditional(Xsg,Xsl,Xtg,Xtl,Ysg,Ysl,Y2,Y3,gamma,alpha1,C);
        options.alpha1=0.9; %   Mc = CMMD_conditional(Xsg,Xsl,Xtg,Xtl,Ysg,Ysl,Y2,Y3,gamma,alpha1,C);

        Cls = [];
        [Zs, Zt] = MRKT(Xs, Xt, Ys, Cls, options);
        Ypre = slda(Zt,Zs,Ys);
        BCA(tr,te)=.5*(mean(Ypre(idsP)==2)+mean(Ypre(idsN)==1));
             
    end
end
disp(mean(mean(BCA,1),2)*100')
