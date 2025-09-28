function [Zs, Zt] = MRKT(Xs, Xt, Ys, Yt0, options)
   

    % Set options
    d = options.d; T = options.T;
    alpha = options.alpha; beta = options.beta;
    rho = options.rho; 
    rho1 = options.rho1;
    clf = options.clf;
    r1 = options.r1;
    r2 = options.r2;
    k = options.k;
    k2 = options.k2;
    mu = options.mu;
    classifier = options.classifier;
    gamma=options.gamma;
    alpha1 = options.alpha1;


    [ms,ns] = size(Xs); [mt,nt] = size(Xt);
    class = unique(Ys); C = length(class);


    %% Initialize P: source domain discriminability
    meanTotal = mean(Xs,2);
    Sw = zeros(ms);
    Sb = zeros(ms);
    for i=1:C
        Xi = Xs(:,Ys==class(i));
        meanClass = mean(Xi,2);
        Hi = eye(size(Xi,2))-1/(size(Xi,2))*ones(size(Xi,2),size(Xi,2));
        Sw = Sw + Xi*Hi*Xi';
        Sb = Sb + size(Xi,2)*(meanClass-meanTotal)*(meanClass-meanTotal)';
    end
    P = zeros(2*ms,2*ms); P(1:ms,1:ms) = Sw;
    P0 = zeros(2*ms,2*ms); P0(1:ms,1:ms) = Sb;
 

    manifold.k = 10; % default set to 10
    manifold.NeighborMode = 'KNN';
    manifold.WeightMode = 'HeatKernel';
    W = lapgraph(Xt',manifold);
    D = full(diag(sum(W,2)));
    L = D-W;
    L = [zeros(ms),zeros(mt); zeros(ms),Xt*L*Xt'];

    % Initialize Q: parameter transfer and regularization |B-A|_F+|B|_F
    Q = [eye(ms),-eye(mt);-eye(ms),2*eye(mt)];

    % Initialize S: target components perservation
    Ht = eye(nt)-1/(nt)*ones(nt,nt);
    S = [zeros(ms),zeros(mt); zeros(ms),Xt*Ht*Xt'];
    %Lambda 算源域
    Dsame_S=0;
    for c=1:C
        e=zeros(ns,1);
        e(Ys==c)=sqrt(1/length(find(Ys==c)));
        e2=-(e*e');
        e2=e2-diag(diag(e2));
        Dsame_S=Dsame_S+ns*e2;
    end
    Dsame_S=Dsame_S+ns*eye(ns);
    % init D_diff according to (12)
    Ddiff_S=0;
    diagE=zeros(ns,1);
    for c=1:C
        e=zeros(ns,1);
        e(Ys==c)=1;
        diagE(Ys==c)=ns-length(find(Ys==c));
        e2=e*e';
        Ddiff_S=Ddiff_S+e2;
    end
    Ddiff_S=Ddiff_S-ones(ns)+diag(diagE);
    Dsame_T=zeros(nt,nt);
    Ddiff_T=zeros(nt,nt);
 %Lambda
 %M1
    if classifier==1
        knn_model = fitcknn(Xs',Ys,'NumNeighbors',1);
        Ytpseudo = knn_model.predict(Xt');
    else
       
        svmmodel = train(double(Ys), sparse(double(Xs')),'-s 1 -B 1.0 -q');
        [Ytpseudo,~,~] = predict(zeros(nt,1), sparse(double(Xt')), svmmodel,'-q');
    end
    if isfield(options,'display')
        fprintf('[init] acc: %.4f\n',getAcc(Ytpseudo,Yt)); 
    end
    [~,Es,~, ~,GEs,~] = DDS(Xs,Ys,C,k,k2);
    [~,Et,~, ~,GEt,~] = DDS(Xt,Ytpseudo,C,k,k2);
   
    Y=[Ys;Ytpseudo];
    flag11=sum(Es,2)>0;flag21=sum(Et,2)>0;
    flag12=sum(GEs,2)>0;flag22=sum(GEt,2)>0;
    %%% Local Xs
    Xsl=Xs(:,flag11);
    Ysl=Ys(flag11);
    %%% Local Xt
    Xtl=Xt(:,flag21);
    %%% Global Xs
    Xsg=Xs(:,flag12);
    Ysg=Ys(flag12);
    %%% Global Xt
    Xtg=Xt(:,flag22);


    M0=CMMD_marginal(Xsg,Xsl,Xtg,Xtl,gamma,alpha1,C);
    XS=[Xsg,Xsl];
    XT=[Xtg,Xtl];
     %M1

    for t = 1:T
        
        Y2=Ytpseudo(flag22);
        Y3=Ytpseudo(flag21);
        %%% The conditional condition of CMMD computed 
        Mc = CMMD_conditional(Xsg,Xsl,Xtg,Xtl,Ysg,Ysl,Y2,Y3,gamma,alpha1,C); %
      
  
        Ns=1/ns*onehot(Ys,unique(Ys)); Nt=zeros(nt,C);
        if ~isempty(Yt0)
            Nt=1/nt*onehot(Yt1,unique(Ys));
            % update Dsame_T
            %Lambda 
        Dsame_T=0;
        for c=1:C
            e=zeros(nt,1);
            e(Yt0==c)=sqrt(1/length(find(Yt0==c)));
            e2=-(e*e');
            e2=e2-diag(diag(e2));
            Dsame_T=Dsame_T+nt*e2;
        end
        Dsame_T=Dsame_T+nt*eye(nt);
        % update Ddiff_T
        Ddiff_T=0;
        diagE=zeros(nt,1);
        for c=1:C
            e=zeros(nt,1);
            e(Yt0==c)=1;
            diagE(Yt0==c)=nt-length(find(Yt0==c));
            e2=e*e';
            Ddiff_T=Ddiff_T+e2;
        end
        Ddiff_T=Ddiff_T-ones(nt)+diag(diagE);
        end
        Dsame=blkdiag(Dsame_S,Dsame_T);
        Ddiff=blkdiag(Ddiff_S,Ddiff_T);
        Dsame=Dsame/norm(Dsame,'fro');
        Ddiff=Ddiff/norm(Ddiff,'fro');
        Lambda=Dsame-rho1*Ddiff;
        %Lambda
       

        X = [Xs,zeros(size(Xt));zeros(size(Xs)),Xt];
        Xp = [XS,zeros(size(XT));zeros(size(XS)),XT];
        %M1
        M1=mu*M0+(1-mu)*Mc;
        M1=M1./norm(M1,'fro');
        M1=Xp*M1*Xp';
         %M1
         %M
        M=[Ns*Ns',-Ns*Nt';-Nt*Ns',Nt*Nt'];  
       
        %M
        
        R = X*(r1*M+(1-r1)*Lambda)*X';        % Generalized eigendecompostion
        Emin = alpha*P +  beta*L + rho*Q + R+ r2*M1; % alpha*P + beta*L + rho*Q + R;
      
        Emax = S + alpha*P0;
        [W,~] = eigs(Emin+10^(-3)*eye(ms+mt), Emax, d, 'SM'); % SM: smallestabs

        % Smallest magnitudes
        A = W(1:ms, :);
        B = W(ms+1:end, :);

        % Embeddings
        Zs = A'*Xs;
        Zt = B'*Xt;
        if options.classifier==1
            knn_model = fitcknn((Zs*hotmatrix(Ys,C,1))',1:C,'NumNeighbors',1);
            Ytpseudo = knn_model.predict((Zt'));
        else
            svmmodel = train(double(Ys), sparse(double(Zs')),'-s 1 -B 1.0 -q');
            [Ytpseudo,~,~] = predict(zeros(nt,1), sparse(double(Zt')), svmmodel,'-q');
        end
        if t>1
            if strcmp(clf,'slda')
                
                Yt0= slda(Zt,Zs,Ys);
                 [Yt1] = TruePseudoLabel(Xs,Xt,B,Yt0);% Calculate yt1 according to knn, only using M, the other two are not available
            elseif strcmp(clf,'svm')
                
                w=ones(size(Ys)); w(Ys==1)=sum(Ys==0)/sum(Ys==1);
                model = libsvmtrain(w,Ys,Zs','-h 0 -t 0 -c 0.125');
                Yt0 = libpredict(ones(size(Zt,2),1),Zt',model);
           end
        end
    end
end

function y_onehot=onehot(y,class)
    % Encode label to onehot form
    % Input:
    % y: label vector, N*1
    % Output:
    % y_onehot: onehot label matrix, N*C

    nc=length(class);
    num=length(y);
    y_onehot=zeros(num, nc);
    for i=1:num
        idx=nc-find(class==y(i))+1;
        y_onehot(i, idx)=1;
    end
end
