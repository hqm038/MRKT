function Out = logm(X)

[V D] = eig(X);  %[V,D] = eig(A) 返回特征值的对角矩阵 D 和矩阵 V，其列是对应的右特征向量，使得 A*V = V*D。
Out = V*diag(log(diag(D)))*V';  %创建对角矩阵或获取矩阵的对角元素
