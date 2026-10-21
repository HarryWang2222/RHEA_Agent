function summary = batchProcessEBSD(inputFolder, outputFolder, options)
%BATCHPROCESSEBSD 使用 MTEX 批量处理 EBSD (.ang) 数据并导出 HDF5 格式
%   summary = batchProcessEBSD(inputFolder, outputFolder, options)
%
%   功能说明：
%       本函数遍历输入文件夹中的所有 .ang 格式 EBSD 文件，使用 MTEX
%       进行晶粒重构、取向分析、晶界提取，并将像素级、晶粒级和晶界级
%       数据以标准 HDF5 格式保存，便于 Python (h5py) 直接读取。
%
%   输入参数：
%       inputFolder  - 字符串，输入文件夹路径，包含 .ang 文件
%       outputFolder - 字符串，输出文件夹路径，用于保存 .h5 文件
%       options      - 结构体，处理配置参数（可选，详见下方默认值）
%
%   Options 结构体字段（默认值）：
%       grainThreshold    - 晶粒重构阈值（度），默认 15
%       minGrainSize      - 最小晶粒像素数，默认 5
%       fillNotIndexed    - 是否填充未索引像素（fill），默认 false
%       alpha             - calcGrains 的 alpha 参数，默认 2.2
%       useParallel       - 是否尝试并行处理，默认 false
%                         【注意】MTEX 对象在 parfor 中的兼容性有限，
%                         默认使用串行 for 循环以确保稳定性。
%       h5ChunkSize       - HDF5 数据集分块大小，默认 1000
%       logToFile         - 是否将日志写入文件，默认 true
%
%   输出：
%       summary - 结构体数组，每个元素对应一个输入文件，包含：
%                 fileName, sampleName, status, errorMessage,
%                 numPixels, numGrains, numBoundaries,
%                 meanGrainArea, meanGOS, processingTime
%
%   调用示例：
%       % 基本用法
%       options.grainThreshold = 15;      % 晶粒重构阈值（度）
%       options.minGrainSize = 5;         % 最小晶粒像素数
%       summary = batchProcessEBSD('./data/EBSD', './output/h5', options);
%
%       % 查看处理失败的文件
%       failed = summary(~strcmp({summary.status}, 'success'));
%       disp({failed.fileName});
%
%   HDF5 文件结构（Python h5py 可直接读取）：
%       /ebsd/pixel/
%           phi1, Phi, phi2    - 像素级 Bunge 欧拉角（度）
%           grainId            - 像素所属晶粒 ID
%           mis2mean           - 像素与晶粒平均取向的 misorientation angle（度）
%           phase              - 像素相 ID
%           x, y               - 像素空间坐标（µm），基于正方形规则网格
%       /grains/
%           grainId            - 晶粒 ID
%           phi1, Phi, phi2    - 晶粒平均取向 Bunge 欧拉角（度）
%           GOS                - Grain Orientation Spread（度）
%           area               - 晶粒面积（µm^2）
%           eqDiameter         - 等效圆直径（µm）
%           aspectRatio        - 椭圆拟合长宽比
%           shapeFactor        - 形状因子（perimeter / equivalentPerimeter）
%           numNeighbors       - 邻居晶粒数量
%           numPixel           - 晶粒包含像素数
%           centroidX, centroidY - 晶粒质心坐标（µm）
%       /boundaries/
%           grainId1, grainId2 - 晶界两侧晶粒 ID
%           misorientationAngle - 晶界取向差角（度）
%           length             - 晶界线段长度（µm）
%           midPointX, midPointY - 晶界中点坐标（µm）
%       /meta/
%           （以 HDF5 属性形式存储）sampleName, processingParams,
%           numPixels, numGrains, numBoundaries, mtexVersion 等
%
%   作者：Kimi Code CLI (自动生成)
%   日期：2026-06-05
%   依赖：MATLAB + MTEX 工具包 (建议 5.8+)

%% ========== 参数初始化和默认值 ==========
if nargin < 2 || isempty(outputFolder)
    error('必须指定 inputFolder 和 outputFolder');
end
if nargin < 3 || isempty(options)
    options = struct();
end

% 强制转换为 char，避免 MATLAB string 类型与 MTEX 不兼容
inputFolder  = char(inputFolder);
outputFolder = char(outputFolder);

% 默认配置
opts = struct();
opts.grainThreshold   = 15;        % 度
opts.minGrainSize     = 5;         % 像素
opts.fillNotIndexed   = false;
opts.alpha            = 2.2;
opts.useParallel      = false;
opts.h5ChunkSize      = 1000;
opts.logToFile        = true;

% 合并用户自定义参数
userFields = fieldnames(options);
for k = 1:length(userFields)
    opts.(userFields{k}) = options.(userFields{k});
end

% 确保输出目录存在
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

% 日志文件
logFile = fullfile(outputFolder, 'batchProcessEBSD.log');
if opts.logToFile
    fidLog = fopen(logFile, 'a');
    if fidLog > 0
        fprintf(fidLog, '\n========== Batch Process Started: %s ==========\n', datestr(now));
        fclose(fidLog);
    end
end

%% ========== 查找输入文件 ==========
angFiles = dir(fullfile(inputFolder, '*.ang'));
if isempty(angFiles)
    logMessage(opts.logToFile, logFile, '警告：在 %s 中未找到 .ang 文件', inputFolder);
    summary = struct([]);
    return;
end

numFiles = length(angFiles);
logMessage(opts.logToFile, logFile, '找到 %d 个 .ang 文件，开始批量处理...', numFiles);

% 初始化 summary
summaryTemplate = struct('fileName', '', 'sampleName', '', 'status', '', ...
    'errorMessage', '', 'numPixels', 0, 'numGrains', 0, 'numBoundaries', 0, ...
    'meanGrainArea', NaN, 'meanGOS', NaN, 'processingTime', 0);
summary = repmat(summaryTemplate, numFiles, 1);

%% ========== 主处理循环 ==========
% 【并行处理说明】
% MTEX 的 EBSD / grain2d 等对象在 parfor 中的传输兼容性较差，
% 特别是涉及 Java 句柄和全局缓存时。因此默认使用串行 for 循环。
% 若确需并行，可考虑以下策略之一：
%   1. 使用 spmd 在每个 worker 上独立启动 MTEX 环境并处理子集文件
%   2. 先串行完成 MTEX 分析，将中间结果保存为 MAT，再并行执行 HDF5 导出
%   3. 将文件列表拆分为多个 MATLAB 会话分别运行
%
% 下面实现了基本的串行/并行分支。

if opts.useParallel
    parfor iFile = 1:numFiles
        summary(iFile) = processSingleFile(iFile, angFiles, outputFolder, opts, logFile, numFiles);
    end
else
    for iFile = 1:numFiles
        summary(iFile) = processSingleFile(iFile, angFiles, outputFolder, opts, logFile, numFiles);
    end
end

logMessage(opts.logToFile, logFile, '========== Batch Process Finished: %s ==========\n', datestr(now));

end % batchProcessEBSD

%% ========================================================================
% 子函数区域
%% ========================================================================

function s = processSingleFile(iFile, angFiles, outputFolder, opts, logFile, numFiles)
%PROCESSSINGLEFILE 处理单个 .ang 文件并返回摘要结构体
    fileName = char(angFiles(iFile).name);
    sampleName = char(regexprep(fileName, '\.ang$', ''));
    filePath = fullfile(angFiles(iFile).folder, fileName);
    h5File = fullfile(outputFolder, [sampleName, '.h5']);
    
    tStart = tic;
    logMessage(opts.logToFile, logFile, '[%3d/%3d] 处理: %s', iFile, numFiles, fileName);
    
    s = struct('fileName', fileName, 'sampleName', sampleName, 'status', '', ...
        'errorMessage', '', 'numPixels', 0, 'numGrains', 0, 'numBoundaries', 0, ...
        'meanGrainArea', NaN, 'meanGOS', NaN, 'processingTime', 0);
    
    try
        %% ---- 1. 数据导入与清理 ----
        [ebsd, loadInfo] = loadAndCleanEBSD(filePath, opts);
        numPixels = length(ebsd);
        
        if numPixels == 0
            error('导入后有效像素数为 0，请检查文件是否损坏或全为未索引');
        end
        
        %% ---- 2. 晶粒重构 ----
        [grains, ebsd] = reconstructGrains(ebsd, opts);
        numGrains = length(grains);
        
        if numGrains == 0
            error('晶粒重构后晶粒数为 0，请检查阈值参数');
        end
        
        %% ---- 3. 计算晶粒属性 ----
        grainData = computeGrainProperties(ebsd, grains);
        
        %% ---- 4. 晶界分析 ----
        boundaryData = computeBoundaryProperties(grains);
        numBoundaries = size(boundaryData.grainId1, 1);
        
        %% ---- 5. 组装元数据 ----
        meta = buildMetadata(ebsd, grains, sampleName, opts, loadInfo);
        
        %% ---- 6. 写入 HDF5 ----
        writeResultsToHDF5(h5File, ebsd, grainData, boundaryData, meta, opts);
        
        %% ---- 7. 记录摘要 ----
        s.status = 'success';
        s.numPixels = numPixels;
        s.numGrains = numGrains;
        s.numBoundaries = numBoundaries;
        s.meanGrainArea = mean(grains.area);
        s.meanGOS = mean(grainData.GOS);
        s.processingTime = toc(tStart);
        
        logMessage(opts.logToFile, logFile, '        -> 成功: %d pixels, %d grains, %d boundaries (%.2f s)', ...
            numPixels, numGrains, numBoundaries, s.processingTime);
        
    catch ME
        s.status = 'failed';
        s.errorMessage = ME.message;
        s.processingTime = toc(tStart);
        
        logMessage(opts.logToFile, logFile, '        -> 失败: %s', ME.message);
        
        % 若 HDF5 文件已部分创建，尝试删除以避免残留
        if isfile(h5File)
            try delete(h5File); catch, end
        end
    end
end

function [ebsd, loadInfo] = loadAndCleanEBSD(filePath, opts)
%LOADANDCLEANEBSD 导入 .ang 文件并进行初步数据清理
%   处理流程：加载 -> gridify（六边形转正方形网格）-> 可选 fill ->
%   移除 notIndexed -> 数据类型防御性清理
%   输入:
%       filePath - 完整文件路径
%       opts     - 配置结构体
%   输出:
%       ebsd     - MTEX EBSD 对象（仅保留 indexed 像素）
%       loadInfo - 结构体，包含原始信息

    % 使用 MTEX 加载 .ang 文件
    % 注意：.ang 文件的空间坐标系与欧拉角参考系可能不一致，需要显式指定 EDAX setting
    filePath = char(filePath);
    
    % 方式1：采用 MTEX 推荐语法，自动推断接口 + 显式指定参考系转换
    try
        ebsd = EBSD.load(filePath, 'convertEuler2SpatialReferenceFrame', 'setting 2');
    catch ME_load
        % 方式2：fallback 到最简调用，让 MTEX 自动推断所有参数
        try
            ebsd = EBSD.load(filePath);
        catch
            % 如果都失败，抛出原始错误并附加诊断信息
            errMsg = sprintf('MTEX 无法加载文件 "%s"。\n可能原因：\n  1. .ang 文件 header 中缺失 crystal symmetry 信息\n  2. MTEX 版本与当前 MATLAB 版本存在兼容性冲突\n  3. .ang 文件格式非标准或已损坏\n原始错误：%s', filePath, ME_load.message);
            error(errMsg);
        end
    end
    
    loadInfo.originalNumPixels = length(ebsd);
    loadInfo.scanUnit = ebsd.scanUnit;
    
    % 将六边形网格重采样为正方形（矩形）规则网格
    % 注意：gridify(ebsd) 无参数时不改变网格类型，仅做结构化识别。
    % 必须显式传入 square unitCell（N×2 数值矩阵）才能真正将 hex grid 转为 square grid。
    hexUC = ebsd.unitCell;                               % 原始 unitCell (N×2 数值矩阵)
    dPos  = mean(sqrt(sum(hexUC.^2, 2)));                % 平均步长
    sqUnitCell = dPos / 2 * [-1 -1; -1 1; 1 1; 1 -1];   % 正方形 unitCell (4×2 数值矩阵)
    ebsd = gridify(ebsd, 'unitCell', sqUnitCell);
    
    % 可选：填充未索引区域（若用户启用）
    % fill 使用周围晶粒的取向进行插值填充
    if opts.fillNotIndexed
        ebsd = fill(ebsd);
    end
    
    % 移除未索引像素（notIndexed）
    ebsd = ebsd('indexed');
    
    loadInfo.indexedNumPixels = length(ebsd);
    
    % 防御性清理：MATLAB string 类型与 MTEX 内部函数存在兼容性冲突
    % 将 ebsd 对象中可能的 string 属性转换为 char 或 double
    try
        if isstring(ebsd.scanUnit)
            ebsd.scanUnit = char(ebsd.scanUnit);
        end
    catch
    end
    
    try
        for i = 1:numel(ebsd.CSList)
            if iscell(ebsd.CSList)
                cs = ebsd.CSList{i};
            else
                cs = ebsd.CSList(i);
            end
            if isobject(cs) && isprop(cs, 'mineral') && isstring(cs.mineral)
                cs.mineral = char(cs.mineral);
                if iscell(ebsd.CSList)
                    ebsd.CSList{i} = cs;
                else
                    ebsd.CSList(i) = cs;
                end
            end
        end
    catch
    end
    
    try
        if istable(ebsd.prop)
            vars = ebsd.prop.Properties.VariableNames;
            for i = 1:numel(vars)
                col = ebsd.prop.(vars{i});
                if isstring(col)
                    numCol = str2double(col);
                    if all(~isnan(numCol))
                        ebsd.prop.(vars{i}) = numCol;
                    else
                        ebsd.prop.(vars{i}) = char(col);
                    end
                end
            end
        elseif isstruct(ebsd.prop)
            fields = fieldnames(ebsd.prop);
            for i = 1:numel(fields)
                val = ebsd.prop.(fields{i});
                if isstring(val)
                    numVal = str2double(val);
                    if all(~isnan(numVal))
                        ebsd.prop.(fields{i}) = numVal;
                    else
                        ebsd.prop.(fields{i}) = char(val);
                    end
                end
            end
        end
    catch
    end
end

function [grains, ebsd] = reconstructGrains(ebsd, opts)
%RECONSTRUCTGRAINS 执行晶粒重构和清理小晶粒
%   输入:
%       ebsd - 清理后的 EBSD 对象（仅 indexed）
%       opts - 配置结构体
%   输出:
%       grains - MTEX grain2d 对象
%       ebsd   - 附加了 grainId 和 mis2mean 的 EBSD 对象

    % 防御性转换：确保 opts 数值参数不是 string 类型
    opts.grainThreshold = double(opts.grainThreshold);
    if isnan(opts.grainThreshold), error('opts.grainThreshold 必须为数值'); end
    opts.minGrainSize = double(opts.minGrainSize);
    if isnan(opts.minGrainSize), error('opts.minGrainSize 必须为数值'); end
    opts.alpha = double(opts.alpha);
    if isnan(opts.alpha), error('opts.alpha 必须为数值'); end
    % 第一次晶粒重构
    [grains, ebsd.grainId, ebsd.mis2mean] = calcGrains(ebsd, ...
        'angle',  opts.grainThreshold * degree, ...
        'alpha',  opts.alpha, ...
        'minPixel', opts.minGrainSize);
    
    % 清理小晶粒：移除像素数小于阈值的晶粒
    % 语法说明：grains(grains.grainSize < N) 选择小晶粒，
    % 然后 ebsd(...) 删除这些晶粒内的所有像素
    smallGrains = grains(grains.grainSize < opts.minGrainSize);
    if ~isempty(smallGrains)
        ebsd(smallGrains) = [];
        
        % 重新计算晶粒（使用清理后的 ebsd）
        [grains, ebsd.grainId, ebsd.mis2mean] = calcGrains(ebsd, ...
            'angle',  opts.grainThreshold * degree, ...
            'alpha',  opts.alpha, ...
            'minPixel', opts.minGrainSize);
    end
    
end

function grainData = computeGrainProperties(ebsd, grains)
%COMPUTEGRAINPROPERTIES 计算晶粒级汇总属性
%   输入:
%       ebsd   - MTEX EBSD 对象
%       grains - MTEX grain2d 对象
%   输出:
%       grainData - 结构体，包含各项晶粒属性数组

    numGrains = length(grains);
    grainData = struct();
    
    % 晶粒 ID
    grainData.grainId = (1:numGrains)';
    
    % 平均取向（Bunge 欧拉角，度）
    % 注意：多相材料需要按相分别计算 meanOrientation
    grainData.phi1 = zeros(numGrains, 1);
    grainData.Phi  = zeros(numGrains, 1);
    grainData.phi2 = zeros(numGrains, 1);
    
    phaseList = unique(grains.phase);
    phaseList = phaseList(phaseList > 0);  % 跳过 notIndexed 相
    for iPhase = 1:length(phaseList)
        phaseId = phaseList(iPhase);
        phaseMask = grains.phase == phaseId;
        phaseGrains = grains(phaseMask);
        meanOri = phaseGrains.meanOrientation;
        grainData.phi1(phaseMask) = meanOri.phi1 ./ degree;
        grainData.Phi(phaseMask)  = meanOri.Phi  ./ degree;
        grainData.phi2(phaseMask) = meanOri.phi2 ./ degree;
    end
    
    % Grain Orientation Spread（度）
    % 多相材料需要按相分别计算 GOS
    grainData.GOS = zeros(numGrains, 1);
    for iPhase = 1:length(phaseList)
        phaseId = phaseList(iPhase);
        phaseMask = grains.phase == phaseId;
        phaseGrains = grains(phaseMask);
        phaseEBSD = ebsd(ebsd.phase == phaseId);
        if isempty(phaseEBSD) || isempty(phaseGrains)
            continue;
        end
        
        % 尝试多种 GOS 获取方式（不同 MTEX 版本接口不同）
        gos = [];
        try
            % 方式1：grain2d 对象的 GOS 属性（MTEX 5.10+ 推荐）
            gos = phaseGrains.GOS;
            % 若最大值小于 pi，视为弧度，需转换为度；否则假设已为度数
            if ~isempty(gos) && max(gos) < pi
                gos = gos ./ degree;
            end
        catch
            try
                % 方式2：grain2d 类方法
                gos = phaseGrains.calcGOS(phaseEBSD) ./ degree;
            catch
                try
                    % 方式3：EBSD 类方法
                    gos = phaseEBSD.calcGOS(phaseGrains) ./ degree;
                catch
                    try
                        % 方式4：独立函数，参数顺序 (grains, ebsd)
                        gos = calcGOS(phaseGrains, phaseEBSD) ./ degree;
                    catch
                        try
                            % 方式5：手动计算（fallback）
                            % GOS = 晶粒内各像素与晶粒平均取向的 misorientation angle 的平均值
                            numPG = length(phaseGrains);
                            gos = zeros(numPG, 1);
                            for iG = 1:numPG
                                g = phaseGrains(iG);
                                % 获取该晶粒内的像素
                                ebsdInGrain = phaseEBSD(g);
                                if ~isempty(ebsdInGrain)
                                    meanOri = g.meanOrientation;
                                    misAngles = angle(ebsdInGrain.orientations, meanOri) ./ degree;
                                    gos(iG) = mean(misAngles);
                                end
                            end
                        catch
                            gos = [];
                        end
                    end
                end
            end
        end
        
        if ~isempty(gos)
            grainData.GOS(phaseMask) = gos;
        end
    end
    
    % 几何属性（以下属性与相无关，可直接计算）
    grainData.area = grains.area;                  % µm^2
    grainData.eqDiameter = 2 * grains.equivalentRadius; % µm
    grainData.aspectRatio = grains.aspectRatio;    % 基于椭圆拟合
    grainData.shapeFactor = grains.shapeFactor;    % perimeter / eqPerimeter
    grainData.numNeighbors = grains.numNeighbors;  % 邻居数量
    grainData.numPixel = grains.grainSize;         % 像素数
    
    % 质心坐标
    % 不同 MTEX 版本中 grains.centroid 返回类型可能不同（vector3d / N×2 矩阵 / cell 等）
    centroid = grains.centroid;
    try
        % 方式1：vector3d 对象（支持 .x / .y）
        grainData.centroidX = centroid.x;
        grainData.centroidY = centroid.y;
    catch
        try
            % 方式2：N×2 或 N×3 数值矩阵
            grainData.centroidX = centroid(:, 1);
            grainData.centroidY = centroid(:, 2);
        catch
            try
                % 方式3：cell 数组（多相情况下可能出现）
                c = vertcat(centroid{:});
                grainData.centroidX = c(:, 1);
                grainData.centroidY = c(:, 2);
            catch
                % 方式4：最终 fallback，用 NaN 填充
                grainData.centroidX = NaN(numGrains, 1);
                grainData.centroidY = NaN(numGrains, 1);
            end
        end
    end
end

function boundaryData = computeBoundaryProperties(grains)
%COMPUTEBOUNDARYPROPERTIES 提取晶界线段及其属性
%   输入:
%       grains - MTEX grain2d 对象
%   输出:
%       boundaryData - 结构体，包含晶界数组

    % 仅提取 indexed 相之间的晶界（排除与 notIndexed 的边界）
    gB = grains.boundary('indexed', 'indexed');
    
    % 过滤边缘晶界（grainId 含 0 表示样品外边界）
    if ~isempty(gB)
        validMask = all(gB.grainId > 0, 2);
        gB = gB(validMask);
    end
    
    % 过滤异相晶界：misorientation 只适用于同相晶界
    % 即使两侧 crystal symmetry 相同（如都是 BCC），只要 phaseId 不同，MTEX 也会报错
    if ~isempty(gB)
        phase1 = grains.phase(gB.grainId(:, 1));
        phase2 = grains.phase(gB.grainId(:, 2));
        samePhaseMask = phase1 == phase2;
        gB = gB(samePhaseMask);
    end
    
    numSeg = length(gB);
    boundaryData = struct();
    
    if numSeg == 0
        % 空数组占位，保持维度一致
        boundaryData.grainId1 = zeros(0, 1, 'uint32');
        boundaryData.grainId2 = zeros(0, 1, 'uint32');
        boundaryData.misorientationAngle = zeros(0, 1);
        boundaryData.length = zeros(0, 1);
        boundaryData.midPointX = zeros(0, 1);
        boundaryData.midPointY = zeros(0, 1);
        return;
    end
    
    % 两侧晶粒 ID
    boundaryData.grainId1 = uint32(gB.grainId(:, 1));
    boundaryData.grainId2 = uint32(gB.grainId(:, 2));
    
    % 晶界取向差角（度）
    % 多相材料下，即使过滤了异相晶界，gB 仍可能包含多个相的同相晶界
    % （如 Nb-Nb 和 Ti-Ti 晶界共存），需要按相分别计算 misorientation
    try
        boundaryData.misorientationAngle = gB.misorientation.angle ./ degree;
    catch ME_mis
        if contains(ME_mis.message, 'single phase')
            misAngles = zeros(numSeg, 1);
            % 按左侧晶粒的相分组计算
            phaseList = unique(grains.phase(gB.grainId(:, 1)));
            for iPhase = 1:length(phaseList)
                phaseId = phaseList(iPhase);
                phaseMask = grains.phase(gB.grainId(:, 1)) == phaseId;
                phaseGB = gB(phaseMask);
                if ~isempty(phaseGB)
                    misAngles(phaseMask) = phaseGB.misorientation.angle ./ degree;
                end
            end
            boundaryData.misorientationAngle = misAngles;
        else
            rethrow(ME_mis);
        end
    end
    
    % 晶界线段长度（µm）
    % length 为 grainBoundary 的属性，返回每个 segment 的长度
    boundaryData.length = gB.length;
    
    % 中点坐标
    % 注意：不同 MTEX 版本中 midPoint 返回类型可能不同（vector3d / N×2 矩阵 / cell）
    mp = gB.midPoint;
    try
        boundaryData.midPointX = mp.x;
        boundaryData.midPointY = mp.y;
    catch
        try
            boundaryData.midPointX = mp(:, 1);
            boundaryData.midPointY = mp(:, 2);
        catch
            boundaryData.midPointX = zeros(numSeg, 1);
            boundaryData.midPointY = zeros(numSeg, 1);
        end
    end
end

function meta = buildMetadata(ebsd, grains, sampleName, opts, loadInfo)
%BUILDMETADATA 构建 HDF5 元数据结构体
    meta = struct();
    meta.sampleName = char(sampleName);
    meta.inputFile = char([sampleName, '.ang']);
    meta.processingDate = datestr(now, 'yyyy-mm-dd HH:MM:SS');
    meta.mtexVersion = getMTEXpref('version');
    
    % 处理参数
    meta.grainThreshold   = opts.grainThreshold;
    meta.minGrainSize     = opts.minGrainSize;
    meta.fillNotIndexed   = opts.fillNotIndexed;
    meta.alpha            = opts.alpha;
    
    % 统计信息
    meta.numPixels     = length(ebsd);
    meta.numGrains     = length(grains);
    meta.numBoundaries = length(grains.boundary); % 总边界 segment 数
    meta.scanUnit      = char(loadInfo.scanUnit);
    meta.originalNumPixels = loadInfo.originalNumPixels;
    meta.indexedNumPixels  = loadInfo.indexedNumPixels;
end

function writeResultsToHDF5(h5File, ebsd, grainData, boundaryData, meta, opts)
%WRITERESULTSTOHDF5 将所有结果写入标准 HDF5 文件
%   使用 h5create + h5write 确保 Python h5py 可直接读取
%   避免使用 MATLAB v7.3 MAT 格式特有的结构

    % 若文件已存在则删除（确保干净写入）
    if isfile(h5File)
        delete(h5File);
    end
    
    %% ---- /ebsd/pixel 组：像素级数据 ----
    % 多相材料下 ebsd.orientations 和 ebsd.mis2mean.angle 只允许单相访问
    % 需要按相分别获取后合并到同一数值数组
    numPixels = length(ebsd);
    phi1 = zeros(numPixels, 1);
    Phi  = zeros(numPixels, 1);
    phi2 = zeros(numPixels, 1);
    misAngle = zeros(numPixels, 1);
    
    phaseList = unique(ebsd.phase);
    phaseList = phaseList(phaseList > 0);  % 跳过 notIndexed 相
    for iPhase = 1:length(phaseList)
        phaseId = phaseList(iPhase);
        phaseMask = ebsd.phase == phaseId;
        phaseEBSD = ebsd(phaseMask);
        
        % Bunge 欧拉角（度）
        pixelOri = phaseEBSD.orientations;
        phi1(phaseMask) = pixelOri.phi1 ./ degree;
        Phi(phaseMask)  = pixelOri.Phi  ./ degree;
        phi2(phaseMask) = pixelOri.phi2 ./ degree;
        
        % mis2mean angle（度）
        misAngle(phaseMask) = phaseEBSD.mis2mean.angle ./ degree;
    end
    
    writeH5Dataset(h5File, '/ebsd/pixel/phi1', phi1, opts.h5ChunkSize);
    writeH5Dataset(h5File, '/ebsd/pixel/Phi',  Phi,  opts.h5ChunkSize);
    writeH5Dataset(h5File, '/ebsd/pixel/phi2', phi2, opts.h5ChunkSize);
    
    % grainId（uint32 节省空间）
    writeH5Dataset(h5File, '/ebsd/pixel/grainId', uint32(ebsd.grainId), opts.h5ChunkSize);
    
    % mis2mean angle
    writeH5Dataset(h5File, '/ebsd/pixel/mis2mean', misAngle, opts.h5ChunkSize);
    
    % phase ID
    writeH5Dataset(h5File, '/ebsd/pixel/phase', uint16(ebsd.phase), opts.h5ChunkSize);
    
    % 空间坐标
    writeH5Dataset(h5File, '/ebsd/pixel/x', ebsd.x, opts.h5ChunkSize);
    writeH5Dataset(h5File, '/ebsd/pixel/y', ebsd.y, opts.h5ChunkSize);
    
    %% ---- /grains 组：晶粒级数据 ----
    grainFields = fieldnames(grainData);
    for k = 1:length(grainFields)
        fieldName = grainFields{k};
        dataPath = ['/grains/', fieldName];
        writeH5Dataset(h5File, dataPath, grainData.(fieldName), opts.h5ChunkSize);
    end
    
    %% ---- /boundaries 组：晶界数据 ----
    boundaryFields = fieldnames(boundaryData);
    for k = 1:length(boundaryFields)
        fieldName = boundaryFields{k};
        dataPath = ['/boundaries/', fieldName];
        writeH5Dataset(h5File, dataPath, boundaryData.(fieldName), opts.h5ChunkSize);
    end
    
    %% ---- /meta 组：元数据（以属性形式存储） ----
    % 使用低级别 API 创建 /meta 组（h5writeatt 要求目标组/数据集已存在）
    fileId = H5F.open(h5File, 'H5F_ACC_RDWR', 'H5P_DEFAULT');
    try
        grpId = H5G.create(fileId, 'meta', 'H5P_DEFAULT', 'H5P_DEFAULT', 'H5P_DEFAULT');
        H5G.close(grpId);
    catch
        % 组已存在，忽略错误
    end
    H5F.close(fileId);
    
    metaFields = fieldnames(meta);
    for k = 1:length(metaFields)
        fieldName = metaFields{k};
        val = meta.(fieldName);
        % 将数值标量转为 double，字符串保持 char
        if islogical(val)
            val = double(val);
        end
        h5writeatt(h5File, '/meta', fieldName, val);
    end
    
    % 同时也在根组写几个关键属性，方便 Python 快速读取
    h5writeatt(h5File, '/', 'sampleName', meta.sampleName);
    h5writeatt(h5File, '/', 'num_pixels', meta.numPixels);
    h5writeatt(h5File, '/', 'num_grains', meta.numGrains);
end

function writeH5Dataset(h5File, datasetPath, data, chunkSize)
%WRITEH5DATASET 创建并写入单个 HDF5 数据集（含压缩和分块）
    if isempty(data)
        % 空数组处理：创建长度为 0 的一维数据集
        h5create(h5File, datasetPath, [0, 1], 'ChunkSize', [1, 1], 'Deflate', 3, 'DataType', class(data));
        return;
    end
    
    % 统一为列向量（若为一维）
    if isvector(data) && ~ischar(data)
        data = data(:);
    end
    
    sz = size(data);
    
    % 自动确定 chunk size（不超过数据维度）
    if isscalar(data)
        chunkSz = [1, 1];
    else
        chunkSz = min(chunkSize, sz);
        chunkSz = max(chunkSz, 1); % 至少为 1
    end
    
    % 确保 chunkSz 不超过 sz
    chunkSz = min(chunkSz, sz);
    
    h5create(h5File, datasetPath, sz, ...
        'ChunkSize', chunkSz, ...
        'Deflate', 5, ...
        'DataType', class(data));
    
    h5write(h5File, datasetPath, data);
end

function logMessage(logToFile, logFile, varargin)
%LOGMESSAGE 输出日志到控制台并可选写入文件
    msg = sprintf(varargin{:});
    fprintf('%s\n', msg);
    
    if logToFile
        fid = fopen(logFile, 'a');
        if fid > 0
            fprintf(fid, '%s\n', msg);
            fclose(fid);
        end
    end
end

% TODO / 已知限制与扩展建议：
% 1. parfor 兼容性：MTEX 的 EBSD/grain2d 对象在并行工作进程间传输时可能因
%    Java 句柄或内部缓存而失败。若需并行，建议使用 spmd 在每个 worker 上
%    独立调用 startup_mtex 并处理子集文件，或预先串行分析再并行导出。
%
% 2. 多相材料：本脚本默认使用 grains.boundary('indexed','indexed') 提取晶界。
%    若需区分不同相之间的晶界，请修改 computeBoundaryProperties 中的相筛选逻辑。
%
% 3. 大文件内存优化：当前实现将所有数据保留在内存后一次性写入 HDF5。
%    若文件极大（> 10^7 像素），可考虑将像素数据分块写入，或使用低级别
%    HDF5 API（H5D.write 分块）减少内存峰值。
%
% 4. .ang 文件坐标系：不同设备/软件导出的 .ang 文件可能存在空间坐标系
%    与欧拉角参考系不一致的问题。若发现取向结果异常，请在 EBSD.load 中
%    添加 'convertEuler2SpatialReferenceFrame' 或相关参数。
%
% 5. 晶界 curvature：MTEX 支持 gB.curvature，若后续分析需要，可在
%    computeBoundaryProperties 中追加 curvature 字段。
