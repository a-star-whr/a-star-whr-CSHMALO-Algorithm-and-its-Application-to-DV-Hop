function [gbest, gbestval, Convergence_curve] = compact_surrogate_hierarchical_MALO_complete(fhd, D, pop_size, iter_max, lb, ub, func_num)
% compact_surrogate_hierarchical_MALO_complete: 压缩紧凑辅助代理分层武术学习算法（完整版）
% 包含完整SL-MALO社会学习机制和四策略更新

%% 参数初始化
Max_FEs = pop_size * iter_max;
rand('state', sum(100*clock));
fitcount = 0;
groups = 5;
sizepop = floor(pop_size / groups);
if sizepop < 1
    sizepop = 1;
    groups = pop_size;
end

% 压缩紧凑参数
Up = 10; % 缩放因子
n = 1000; % 虚拟种群大小
mu_cell = cell(1, groups); % 每个子群的均值向量
sigma_cell = cell(1, groups); % 每个子群的标准差向量

% 代理模型参数
gs = min(100, D);
hx = [];
hf = [];

Convergence_curve = inf(1, iter_max);
gen = 0;

%% ======================== %%
%% 压缩紧凑初始化 %%
%% ======================== %%
for g = 1:groups
    % 初始化概率模型参数
    mu_cell{g} = zeros(1, D);
    sigma_cell{g} = 10 * ones(1, D); % 初始标准差设为10
    
    % 生成初始采样个体
    group(g).pos = zeros(sizepop, D+1); % 最后一列存储策略标签 (0,1,2,3)
    for i = 1:sizepop
        group(g).pos(i, 1:D) = Up * generateIndividualR(mu_cell{g}, sigma_cell{g});
    end
    
    % 随机分配初始策略 (0或1，在探索阶段)
    group(g).pos(:, D+1) = randsample([0, 1], sizepop, true)';
    
    % 初始评估
    temp_pos = group(g).pos(:, 1:D);
    group(g).fitness = zeros(sizepop, 1);
    for i = 1:sizepop
        f_val = feval(fhd, temp_pos(i, :)', func_num);
        fitcount = fitcount + 1;
        group(g).fitness(i) = f_val;
        hx = [hx; temp_pos(i, :)];
        hf = [hf, f_val];
    end
    group(g).prefitness = group(g).fitness;
    
    % 初始化子群最优和最差
    [~, id_b] = min(group(g).fitness);
    group(g).fbest = group(g).fitness(id_b);
    group(g).xbest = group(g).pos(id_b, 1:D)';
    group(g).xbest = group(g).xbest(:)';
    
    [~, id_w] = max(group(g).fitness);
    group(g).fworst = group(g).fitness(id_w);
    group(g).xworst = group(g).pos(id_w, 1:D)';
    group(g).xworst = group(g).xworst(:)';
end

% 全局最优
[TotalBest, ~] = min([group(1:groups).fbest]);
g_idx = find([group(1:groups).fbest] == TotalBest, 1);
TotalBestPosition = group(g_idx).xbest;

%% 主循环
while fitcount < Max_FEs && gen < iter_max
    gen = gen + 1;
    
    %% Step 1: 构建RBF代理模型
    if length(hf) < 5
        FUN = @(x) min(hf) * ones(1, size(x, 2));
    else
        [ghf_sort, idx] = sort(hf);
        N_use = min(gs, length(hf));
        ghx_train = hx(idx(1:N_use), :);
        ghf_train = ghf_sort(1:N_use)';
        
        tolerance = 1e-8;
        [ghx_unique, ~, ic] = unique(round(ghx_train ./ tolerance) .* tolerance, 'rows');
        if isempty(ghx_unique)
            FUN = @(x) min(ghf_train) * ones(1, size(x, 2));
        else
            ghf_unique = accumarray(ic, ghf_train', [], @min);
            ghf_unique = ghf_unique(ghf_unique > -inf);
            if length(ghf_unique) < 2
                FUN = @(x) min(ghf_unique) * ones(1, size(x, 2));
            else
                spread = max(median(pdist(ghx_unique)), 1e-6) / sqrt(D);
                lambda = 1e-3;
                try
                    net = stable_rbf(ghx_unique, ghf_unique(:), spread, lambda);
                    FUN = @(x) predict_rbf(net, x')';
                catch
                    FUN = @(x) min(ghf_unique) * ones(1, size(x, 2));
                end
            end
        end
    end
    
    %% =================================================================== %%
    %% Step 2: 【内层优化器】完整SL-MALO社会学习机制（含四策略） %%
    %% =================================================================== %%
    local_pop_size = 50;
    max_local_gen = 50 * D;
    
    % 使用与 SL_MALO.m 完全一致的内层优化器（含压缩紧凑）
    [surrogate_best, ~] = compact_local_search_SL_MALO_full_consistent(FUN, D, local_pop_size, max_local_gen, lb, ub);
    surrogate_best = surrogate_best(:)';
    
    real_value = feval(fhd, surrogate_best', func_num);
    fitcount = fitcount + 1;
    hx = [hx; surrogate_best];
    hf = [hf, real_value];
    
    if real_value < TotalBest
        TotalBest = real_value;
        TotalBestPosition = surrogate_best;
        for g = 1:groups
            group(g).fbest = TotalBest;
            group(g).xbest = TotalBestPosition;
        end
    end
    
    %% =================================================================== %%
    %% Step 3: 【外层算法】执行原始version18的4策略MALO更新 %%
    %% =================================================================== %%
    x_ratio = 1 - gen / iter_max;
    a2 = x_ratio * sin(3*pi/5 + sin(3*pi*x_ratio/5)) * 3.3;
    
    % 计算所有子群当前最优中心
    bests = [];
    for g = 1:groups
        xbest_row = group(g).xbest(:)';
        bests = [bests; xbest_row];
    end
    all_center = mean(bests, 1);
    
    for g = 1:groups
        xmean = mean(group(g).pos(:, 1:D), 1);
        bw_dis = norm(group(g).xbest - group(g).xworst) + 1e-10;
        
        % 每隔10代进行一次交流 & 更新劣质个体策略
        if rem(gen, 10) == 0
            group(g).fbest = TotalBest;
            group(g).xbest = TotalBestPosition;
            
            [~, I] = sort(group(g).fitness);
            [~, II] = sort(I);
            worse_count = floor(sizepop * 0.2);
            last_II = II(end-worse_count+1:end);
            
            for k = 1:length(last_II)
                group(g).pos(last_II(k), end) = randsample([0, 1], 1, true);
            end
        end
        
        new_candidates = [];
        candidate_info = [];
        
        for i = 1:sizepop
            current = group(g).pos(i, 1:D);
            strategy = group(g).pos(i, end);
            grama = 1 - (-1 + 1/tanh(0.1 * group(g).fitness(i)/(group(g).fbest + 1e-10))) / (-1 + 1/tanh(0.1));
            
            % 判断是否进入开发阶段
            is_development = (gen > 0.6 * iter_max);
            
            % 根据阶段决定可用策略
            if ~is_development % 探索阶段 (t <= 3/5 T)
                if gen == 1
                    if strategy == 0
                        led = abs(Levy(D));
                        Xnew = current + a2*(xmean - current) + led.*(group(g).xbest - current);
                    else
                        X_rand = lb + (ub - lb).*rand(1, D);
                        Xnew = X_rand + a2*(current - group(g).xworst);
                    end
                else
                    % 效果不好则切换策略
                    if group(g).fitness(i) >= group(g).prefitness(i)
                        group(g).pos(i, end) = 1 - strategy;
                    end
                    
                    if group(g).pos(i, end) == 0
                        led = abs(Levy(D));
                        Xnew = current + a2*(xmean - current) + led.*(group(g).xbest - current);
                    else
                        X_rand = lb + (ub - lb).*rand(1, D);
                        Xnew = X_rand .* Levy(D) + a2*(current - group(g).xworst);
                    end
                end
            else % 开发阶段 (t > 3/5 T)
                v = current - group(g).xworst;
                G = v ./ bw_dis;
                a_vec = exp(G);
                
                if gen == round(0.6*iter_max)+1 % 第一次进入开发阶段
                    group(g).pos(i, end) = randsample([2, 3], 1, true);
                else
                    if strategy == 2 || strategy == 3
                        if group(g).fitness(i) >= group(g).prefitness(i)
                            group(g).pos(i, end) = 5 - strategy; % 2<->3
                        end
                    elseif strategy == 0 || strategy == 1
                        % 自动升级为开发策略
                        group(g).pos(i, end) = randsample([2, 3], 1, true);
                    end
                end
                
                if group(g).pos(i, end) == 2
                    % 策略2：xbest .* a + a2 * dist_ratio * random
                    x1_idx = randi([1, sizepop]);
                    x2_idx = randi([1, sizepop]);
                    while x1_idx == x2_idx
                        x2_idx = randi([1, sizepop]);
                    end
                    Xr1 = group(g).pos(x1_idx, 1:D);
                    Xr2 = group(g).pos(x2_idx, 1:D);
                    dist_ratio = sqrt(sum((Xr1 - Xr2).^2)) / bw_dis;
                    X_rand = lb + (ub - lb).*rand(1, D);
                    Xnew = group(g).xbest .* a_vec + a2 * dist_ratio * X_rand;
                elseif group(g).pos(i, end) == 3
                    % 策略3：xbest .* |Levy| + a2*(xi - xmean)
                    Xnew = group(g).xbest .* abs(Levy(D)) + a2*(current - xmean);
                else
                    error('Invalid strategy in development phase.');
                end
            end
            
            % 边界处理
            if isscalar(lb)
                Xnew = max(lb, min(ub, Xnew));
            else
                for d = 1:D
                    Xnew(d) = max(lb(d), min(ub(d), Xnew(d)));
                end
            end
            
            % 代理预筛选
            f_pred = FUN(Xnew');
            if f_pred < group(g).prefitness(i)
                new_candidates = [new_candidates; Xnew];
                candidate_info = [candidate_info; g, i];
            end
        end
        
        % 批量真实评估候选解
        if ~isempty(new_candidates)
            [~, ~, ip] = intersect(hx, new_candidates, 'rows');
            if ~isempty(ip)
                new_candidates(ip, :) = [];
                candidate_info(ip, :) = [];
            end
            for k = 1:size(new_candidates, 1)
                if fitcount >= Max_FEs
                    break;
                end
                f_real = feval(fhd, new_candidates(k, :)', func_num);
                fitcount = fitcount + 1;
                hx = [hx; new_candidates(k, :)];
                hf = [hf, f_real];
                g_idx = candidate_info(k, 1);
                i_idx = candidate_info(k, 2);
                if f_real < group(g_idx).fitness(i_idx)
                    % 更新概率模型
                    mu_cell{g_idx} = updateMuPV(new_candidates(k, :), group(g_idx).pos(i_idx, 1:D), mu_cell{g_idx}, n, D);
                    sigma_cell{g_idx} = updateSicmaPV(new_candidates(k, :), group(g_idx).pos(i_idx, 1:D), mu_cell{g_idx}, sigma_cell{g_idx}, n, D);
                    
                    group(g_idx).pos(i_idx, 1:D) = new_candidates(k, :);
                    group(g_idx).fitness(i_idx) = f_real;
                    group(g_idx).prefitness(i_idx) = f_real;
                end
            end
        end
        
        % 更新子群最差
        [~, id_w] = max(group(g).fitness);
        group(g).fworst = group(g).fitness(id_w);
        group(g).xworst = group(g).pos(id_w, 1:D)';
        group(g).xworst = group(g).xworst(:)';
        
        % 更新子群最优
        [~, id_b] = min(group(g).fitness);
        group(g).fbest = group(g).fitness(id_b);
        group(g).xbest = group(g).pos(id_b, 1:D)';
        group(g).xbest = group(g).xbest(:)';
        
        % 更新全局最优
        if group(g).fbest < TotalBest
            TotalBest = group(g).fbest;
            TotalBestPosition = group(g).xbest;
        end
    end
    
    Convergence_curve(gen) = TotalBest;
    if fitcount >= Max_FEs
        break;
    end
end

% 填充剩余收敛曲线
if gen < iter_max
    Convergence_curve(gen+1:end) = TotalBest;
end

gbest = TotalBestPosition;
gbestval = TotalBest;
end

%% =================================================================== %%
%% 子函数1：完整SL-MALO社会学习机制（含四策略）- 压缩紧凑 + 严格一致版本 %%
%% =================================================================== %%
function [best_pos, best_val] = compact_local_search_SL_MALO_full_consistent(FUN, D, pop_size, max_gen, lb, ub)
% 在代理模型上运行 SL-MALO，行为与主算法 SL_MALO.m 完全一致
% 同时集成压缩紧凑概率模型（Compact CMA-ES 风格）

alpha = 0.1;
M = pop_size;
beta = 0.01;
c3 = D / M * beta;
Up = 10;

% 初始化压缩紧凑模型
mu_local = zeros(1, D);
sigma_local = 10 * ones(1, D);

% 初始化种群（含策略标签）
pos = zeros(pop_size, D + 1); % 最后一列：策略编号 (0,1,2,3)

for i = 1:pop_size
    pos(i, 1:D) = Up * generateIndividualR(mu_local, sigma_local);
end

% 随机分配初始策略（0 或 1）
pos(:, D+1) = randsample([0, 1], pop_size, true)';

% 评估初始适应度（仅代理）
fitness = arrayfun(@(i) FUN(pos(i,1:D)'), 1:pop_size)';
prefitness = fitness;

% 找到最优和最差
[fbest, ibest] = min(fitness);
[fworst, iworst] = max(fitness);
xbest = pos(ibest, 1:D);
xworst = pos(iworst, 1:D);

best_val = fbest;
best_pos = xbest;

% 计算学习概率 PL（按 rank 下降）
PL = ((0:pop_size-1)' ./ pop_size) .^ log(sqrt(ceil(D/M)));

for t = 1:max_gen
    x_ratio = 1 - t / max_gen;
    a2 = x_ratio * sin(3*pi/5 + sin(3*pi*x_ratio/5)) * 3.3;

    % 每代先排序（升：最差在后，最好在前）
    [sorted_f, idx] = sort(fitness, 'ascend');
    pos = pos(idx, :);
    fitness = sorted_f;
    prefitness = prefitness(idx);

    % 更新全局最优和最差（排序后：最后一个是 worst，第一个是 best）
    xbest = pos(1, 1:D);
    xworst = pos(end, 1:D);
    fbest = fitness(1);
    fworst = fitness(end);

    if fbest < best_val
        best_val = fbest;
        best_pos = xbest;
    end

    global_center = mean(pos(:,1:D), 1); % 1 x D

    for i = 1:pop_size
        current = pos(i, 1:D);
        strategy = pos(i, D+1);
        social_learn = rand < PL(i);

        if social_learn
            % 社会学习：向全局最优和全局中心学习
            r1 = rand(1,D); r2 = rand(1,D);
            Xnew = current + r1.*(best_pos - current) + c3*r2.*(global_center - current);
        else
            % MALO 四策略更新（严格复刻 SL_MALO.m）
            grama = 1 - (-1 + 1/tanh(alpha * fitness(i)/(fbest + 1e-10))) / (-1 + 1/tanh(alpha));

            if t <= (3/5) * max_gen  % 探索阶段
                if t == 1
                    if strategy == 0
                        led = abs(Levy(D));
                        Xnew = current + a2*(mean(pos(:,1:D),1) - current) + led.*(xbest - current);
                    else
                        X_rand = lb + (ub - lb).*rand(1,D);
                        Xnew = X_rand + a2*(current - xworst);
                    end
                else
                    if fitness(i) >= prefitness(i)
                        pos(i, D+1) = 1 - strategy; % 0<->1
                    end
                    updated_strategy = pos(i, D+1);
                    if updated_strategy == 0
                        led = abs(Levy(D));
                        Xnew = current + a2*(mean(pos(:,1:D),1) - current) + led.*(xbest - current);
                    else
                        X_rand = lb + (ub - lb).*rand(1,D);
                        Xnew = X_rand .* Levy(D) + a2*(current - xworst);
                    end
                end
            else  % 开发阶段
                v = current - xworst;
                bw_dis = norm(xbest - xworst) + 1e-10;
                G = v ./ bw_dis;
                a_vec = exp(G);

                if t == floor((3/5)*max_gen) + 1  % 第一次进入开发阶段
                    pos(i, D+1) = randsample([2, 3], 1, true);
                else
                    current_strat = pos(i, D+1);
                    if current_strat == 2 || current_strat == 3
                        if fitness(i) >= prefitness(i)
                            pos(i, D+1) = 5 - current_strat; % 2<->3
                        end
                    elseif current_strat == 0 || current_strat == 1
                        % 自动升级为开发策略
                        pos(i, D+1) = randsample([2, 3], 1, true);
                    end
                end

                final_strat = pos(i, D+1);
                if final_strat == 2
                    idx1 = randi([1, pop_size]); idx2 = randi([1, pop_size]);
                    while idx1 == idx2, idx2 = randi([1, pop_size]); end
                    Xr1 = pos(idx1, 1:D); Xr2 = pos(idx2, 1:D);
                    dist_ratio = sqrt(sum((Xr1 - Xr2).^2)) / bw_dis;
                    X_rand = lb + (ub - lb).*rand(1,D);
                    Xnew = xbest .* a_vec + a2 * dist_ratio * X_rand;
                elseif final_strat == 3
                    Xnew = xbest .* abs(Levy(D)) + a2*(current - mean(pos(:,1:D),1));
                else
                    error('Invalid strategy in development phase.');
                end
            end
        end

        % 边界处理
        if isscalar(lb)
            Xnew = max(lb, min(ub, Xnew));
        else
            for d = 1:D
                Xnew(d) = max(lb(d), min(ub(d), Xnew(d)));
            end
        end

        % 代理评估
        f_pred = FUN(Xnew');

        % 更新（仅当更好时）
        if f_pred < fitness(i)
            % 更新压缩紧凑模型
            mu_local = updateMuPV(Xnew, current, mu_local, pop_size, D);
            sigma_local = updateSicmaPV(Xnew, current, mu_local, sigma_local, pop_size, D);
            
            pos(i, 1:D) = Xnew;
            prefitness(i) = f_pred;
            fitness(i) = f_pred;

            if f_pred < best_val
                best_val = f_pred;
                best_pos = Xnew;
            end
        end
    end
end

best_pos = best_pos(:)'; % 确保行向量
end

%% =================================================================== %%
%% 压缩紧凑核心函数%%
%% =================================================================== %%
function x = generateIndividualR(P, sigma2)
nv = length(P);
x = 2 * ones(1, nv);

for i = 1:nv
    trial = 0;
    while ((abs(x(i)) > 1) && trial < 10)
        trial = trial + 1;
        x(i) = randn * sqrt(sigma2(i)) + P(i);
    end
    if (abs(x(i)) > 1)
        x(i) = truncrndn(rand, P(i), sqrt(sigma2(i)));
    end
end
end

function rndfuncout = truncrndn(r, m, sigma)
nmin = -1;
nmax = 1;

s1 = sqrt(2) * sigma;
pdfmax = (nmax - m) / s1;
pdfmin = (nmin - m) / s1;

umin = myerf(pdfmin);
umax = myerf(pdfmax);

u0 = r;
u = umin + (umax - umin) .* u0;

me = myerfinv(u);
rndfuncout = s1 .* me + m;
end

function result = myerf(xin)
% ERF核心算法
xbreak = 0.46875;
if (abs(xin) <= xbreak)
    acoef = [3.16112374387056560e00; 1.13864154151050156e02; 3.77485237685302021e02; 3.20937758913846947e03; 1.85777706184603153e-1];
    bcoef = [2.36012909523441209e01; 2.44024637934444173e02; 1.28261652607737228e03; 2.84423683343917062e03];
    
    y = abs(xin);
    z = y .* y;
    xnum = acoef(5) * z;
    xden = z;
    for index = 1:3
        xnum = (xnum + acoef(index)) .* z;
        xden = (xden + bcoef(index)) .* z;
    end
    result = xin .* (xnum + acoef(4)) ./ (xden + bcoef(4));
end

if ((abs(xin) > xbreak) && (abs(xin) <= 4.))
    ccoef = [5.64188496988670089e-1; 8.88314979438837594e00; 6.61191906371416295e01; 2.98635138197400131e02; 8.81952221241769090e02; 1.71204761263407058e03; 2.05107837782607147e03; 1.23033935479799725e03; 2.15311535474403846e-8];
    dcoef = [1.57449261107098347e01; 1.17693950891312499e02; 5.37181101862009858e02; 1.62138957456669019e03; 3.29079923573345963e03; 4.36261909014324716e03; 3.43936767414372164e03; 1.23033935480374942e03];
    
    y = abs(xin);
    xnum = ccoef(9) * y;
    xden = y;
    for index = 1:7
        xnum = (xnum + ccoef(index)) .* y;
        xden = (xden + dcoef(index)) .* y;
    end
    result = (xnum + ccoef(8)) ./ (xden + dcoef(8));
    z = fix(y * 16) / 16;
    del = (y - z) .* (y + z);
    result = exp(-z .* z) .* exp(-del) .* result;
end

if (abs(xin) > 4.0)
    p = [3.05326634961232344e-1; 3.60344899949804439e-1; 1.25781726111229246e-1; 1.60837851487422766e-2; 6.58749161529837803e-4; 1.63153871373020978e-2];
    q = [2.56852019228982242e00; 1.87295284992346047e00; 5.27905102951428412e-1; 6.05183413124413191e-2; 2.33520497626869185e-3];
    
    y = abs(xin);
    z = 1 ./ (y .* y);
    xnum = p(6) .* z;
    xden = z;
    for index = 1:4
        xnum = (xnum + p(index)) .* z;
        xden = (xden + q(index)) .* z;
    end
    result = z .* (xnum + p(5)) ./ (xden + q(5));
    result = (1 / sqrt(pi) - result) ./ y;
    z = fix(y * 16) / 16;
    del = (y - z) .* (y + z);
    result = exp(-z .* z) .* exp(-del) .* result;
end

if (xin > xbreak)
    result = (0.5 - result) + 0.5;
end

if (xin < -xbreak)
    result = (-0.5 + result) - 0.5;
end
end

function xo = myerfinv(yo)
% 逆误差函数
acoef = [0.886226899 -1.645349621 0.914624893 -0.140543331];
bcoef = [-2.118377725 1.442710462 -0.329097515 0.012229801];
ccoef = [-1.970840454 -1.624906493 3.429567803 1.641345311];
dcoef = [3.543889200 1.637067800];

y0 = .7;

if (abs(yo) <= y0)
    z = yo .^ 2;
    xo = yo .* (((acoef(4) * z + acoef(3)) .* z + acoef(2)) .* z + acoef(1)) ./ ((((bcoef(4) * z + bcoef(3)) .* z + bcoef(2)) .* z + bcoef(1)) .* z + 1);
end

if ((y0 < yo) && (yo < 1))
    z = sqrt(-log((1 - yo) / 2));
    xo = (((ccoef(4) * z + ccoef(3)) .* z + ccoef(2)) .* z + ccoef(1)) ./ ((dcoef(2) * z + dcoef(1)) .* z + 1);
end

if ((-y0 > yo) && (yo > -1))
    z = sqrt(-log((1 + yo) / 2));
    xo = -(((ccoef(4) * z + ccoef(3)) .* z + ccoef(2)) .* z + ccoef(1)) ./ ((dcoef(2) * z + dcoef(1)) .* z + 1);
end
end

function ssicma = updateSicmaPV(win, los, mu, sicma, Np, dim)
sicma2 = sicma .^ 2;
ssicma2 = sicma2;
mmu = mu;

for k = 1:dim
    dm = (1 / Np) * (win(k) - los(k));
    mmu(k) = mu(k) + dm;
    A = mu(k) .^ 2;
    B = mmu(k) .^ 2;
    C = (1 / Np) * (win(k) .^ 2 - los(k) .^ 2);
    dsicma2 = A - B + C;
    
    if abs(dsicma2) < sicma2(k)
        ssicma2(k) = sicma2(k) + dsicma2;
    else
        ssicma2(k) = sicma2(k);
    end
end
ssicma = sqrt(ssicma2);
end

function mmu = updateMuPV(win, lost, mu, Np, dim)
mmu = mu;
for k = 1:dim
    dm = (1 / Np) * (win(k) - lost(k));
    if (abs(mu(k) + dm) <= 1)
        mmu(k) = mu(k) + dm;
    end
end
end

%% =================================================================== %%
%% 其他辅助函数 %%
%% =================================================================== %%
function net = stable_rbf(X_train, Y_train, spread, lambda)
[N, D] = size(X_train);
Y_train = Y_train(:);
XX = sum(X_train .^ 2, 2);
Dmat = XX + XX' - 2 * X_train * X_train';
Phi = exp(-Dmat / (2 * spread ^ 2 + 1e-10));
A = Phi + lambda * eye(N) + 1e-10 * max(diag(Phi)) * eye(N);
W = A \ Y_train;
net = struct('X_train', X_train, 'W', W, 'spread', spread);
end

function y = predict_rbf(net, X_test)
Xc = net.X_train;
W = net.W;
s = net.spread;
[S, D] = size(X_test);
y = zeros(S, 1);
for i = 1:S
    diff = Xc - repmat(X_test(i, :), size(Xc, 1), 1);
    dvec = sum(diff .^ 2, 2);
    phi = exp(-dvec / (2 * s ^ 2 + 1e-10));
    y(i) = phi' * W;
end
end

function o = Levy(d)
beta = 1.5;
sigma = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ^ ((beta - 1) / 2))) ^ (1 / beta);
u = randn(1, d) * sigma;
v = randn(1, d);
o = u ./ abs(v) .^ (1 / beta);
end