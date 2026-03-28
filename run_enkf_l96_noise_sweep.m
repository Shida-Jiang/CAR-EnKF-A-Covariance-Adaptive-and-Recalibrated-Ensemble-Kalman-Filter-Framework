%This code takes about 7 hours to run. If you want to decrease the
%runtime, adjust params.numTrials
function sweep = run_enkf_l96_noise_sweep(noiseScales)
%RUN_ENKF_L96_NOISE_SWEEP
% Sweep the Lorenz-96 benchmark across different measurement-noise scales
% and compare six algorithms:
%   1) Stoch EnKF
%   2) Stoch EnKF + I1
%   3) Stoch EnKF + I1+I2
%   4) ETKF
%   5) ETKF + I1
%   6) ETKF + I1+I2
%
% Improvement 1: recalibration + conditional back-out
% Improvement 2: adaptive covariance compensation
%
% This sweep code suppresses the original time-series figures and text
% output. It only generates a summary figure versus measurement-noise scale.
%
% Input:
%   noiseScales : optional vector of multiplicative factors applied to
%                 params.obsStd. If omitted, the default grid
%                 10.^(-1:0.25:2) is used.
%
% Output:
%   sweep : struct containing the noise scales, algorithm names, and
%           post-burn-in RMSE metrics for all algorithms.

    if nargin < 1 || isempty(noiseScales)
        noiseScales = 10.^(-1:0.25:2);
        %noiseScales = 1;
    end
    noiseScales = noiseScales(:).';

    nScale = numel(noiseScales);
    algNames = {};
    stateRMSE_post = [];
    obsRMSE_post = [];
    unobsRMSE_post = [];
    summaryTables = cell(nScale,1);

    for s = 1:nScale
        params = default_params(noiseScales(s));
        results = compare_filters_mc(params);
        summaryTables{s} = results.summaryTable;

        if s == 1
            algNames = results.algNames;
            nAlg = numel(algNames);
            stateRMSE_post = zeros(nAlg, nScale);
            obsRMSE_post = zeros(nAlg, nScale);
            unobsRMSE_post = zeros(nAlg, nScale);
        end

        summary = results.summaryTable;
        stateRMSE_post(:,s) = summary.StateRMSE_postBurnIn;
        obsRMSE_post(:,s) = summary.ObservedStateRMSE_postBurnIn;
        unobsRMSE_post(:,s) = summary.UnobservedStateRMSE_postBurnIn;
    end

    sweep.noiseScales    = noiseScales;
    sweep.algNames       = algNames;
    sweep.stateRMSE_post = stateRMSE_post;
    sweep.obsRMSE_post   = obsRMSE_post;
    sweep.unobsRMSE_post = unobsRMSE_post;
    sweep.summaryTables  = summaryTables;

    plot_noise_sweep_results(sweep);
end

function params = default_params(obsNoiseScale)
    if nargin < 1 || isempty(obsNoiseScale)
        obsNoiseScale = 1;
    end
    params.seed             = 1;

    % Lorenz-96 benchmark
    params.n                = 40;
    params.F                = 8.0;
    params.dt               = 0.05;
    params.obsGap           = 1;        % assimilation every obsGap model steps
    params.numCycles        = 120;
    params.spinupSteps      = 1000;

    % Observations: evenly spaced, quadratic operator y = x(obs).^2 + v
    params.obsIndices       = 1:2:params.n;
    params.obsStd           = (1.0/100) * obsNoiseScale;

    % Ensemble / prior
    params.Ne               = 50;
    params.initStd          = 1.0;

    % Base settings for the algorithm suite
    params.inflation        = 1.05;
    params.recalibrate      = true;
    params.beta0            = 2;
    params.lambda           = 0.9;
    params.tau              = 0.7;      % interpreted as tau_eff = tau * m
    params.mu               = 0.1;
    params.betamin          = 0;
    params.betamax          = 1e6;

    % Monte Carlo
    params.numTrials        = 1000;

    % Evaluation / plotting
    params.evalBurnIn       = 10;
end

function algs = build_algorithm_configs(params)
    baseInfl = params.inflation;

    proto = make_alg_config('', '', 1, false, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs  = repmat(proto, 6, 1);

    algs(1) = make_alg_config('stochastic_enkf', 'Stoch EnKF', ...
        baseInfl, false, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(2) = make_alg_config('stochastic_enkf', 'Stoch EnKF + I1', ...
        baseInfl, true, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(3) = make_alg_config('stochastic_enkf', 'Stoch EnKF + I1+I2', ...
        1.0, true, false, params.beta0, params.lambda, params.tau, params.mu, params.betamin, params.betamax);

    algs(4) = make_alg_config('etkf', 'ETKF', ...
        baseInfl, false, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(5) = make_alg_config('etkf', 'ETKF + I1', ...
        baseInfl, true, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(6) = make_alg_config('etkf', 'ETKF + I1+I2', ...
        1.0, true, false, params.beta0, params.lambda, params.tau, params.mu, params.betamin, params.betamax);
end

function alg = make_alg_config(family, label, inflation, recalibrate, sampleCorrection, beta0, lambda, tau, mu, betamin, betamax)
    alg.family           = family;
    alg.label            = label;
    alg.inflation        = inflation;
    alg.recalibrate      = recalibrate;
    alg.sampleCorrection = sampleCorrection;
    alg.beta0            = beta0;
    alg.lambda           = lambda;
    alg.tau              = tau;
    alg.mu               = mu;
    alg.betamin          = betamin;
    alg.betamax          = betamax;
end

function results = compare_filters_mc(params)
    algs     = build_algorithm_configs(params);
    algNames = {algs.label};
    nAlg     = numel(algs);
    T        = params.numCycles;

    stateRMSE_sq = zeros(nAlg, T+1);
    obsRMSE_sq   = zeros(nAlg, T+1);
    unobsRMSE_sq = zeros(nAlg, T+1);
    aneesSum     = zeros(nAlg, T+1);
    betaSum      = zeros(nAlg, T+1);

    finalTrialVisualization = struct();

    for trial = 1:params.numTrials
        trialResults = run_single_trial(params, algs, trial);

        stateRMSE_sq = stateRMSE_sq + trialResults.stateErr.^2;
        obsRMSE_sq   = obsRMSE_sq   + trialResults.obsErr.^2;
        unobsRMSE_sq = unobsRMSE_sq + trialResults.unobsErr.^2;
        aneesSum     = aneesSum     + trialResults.neesTime;
        betaSum      = betaSum      + trialResults.betaHist;

        if trial == params.numTrials
            finalTrialVisualization = trialResults.visualization;
        end
    end

    stateRMSE = sqrt(stateRMSE_sq / params.numTrials);
    obsRMSE   = sqrt(obsRMSE_sq   / params.numTrials);
    unobsRMSE = sqrt(unobsRMSE_sq / params.numTrials);
    aneesTime = aneesSum / params.numTrials;
    betaMean  = betaSum  / params.numTrials;

    % Post-burn-in pooled RMSE over both trials and assimilation cycles.
    % Index 1 corresponds to cycle 0, so cycle k corresponds to index k+1.
    errIdx = (params.evalBurnIn + 2):(T + 1);
    if isempty(errIdx)
        errIdx = T + 1;
    end

    stateRMSE_post = sqrt(sum(stateRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));
    obsRMSE_post   = sqrt(sum(obsRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));
    unobsRMSE_post = sqrt(sum(unobsRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));

    meanANEES_post = sum(aneesTime(:, errIdx), 2) ./ ...
        sum(~isnan(aneesTime(:, errIdx)), 2);

    meanBeta_post = sum(betaMean(:, errIdx), 2) ./ ...
        sum(~isnan(betaMean(:, errIdx)), 2);

    finalIdx = T + 1;
    summaryTable = table(algNames(:), ...
        stateRMSE_post, ...
        obsRMSE_post, ...
        unobsRMSE_post, ...
        stateRMSE(:, finalIdx), ...
        obsRMSE(:, finalIdx), ...
        unobsRMSE(:, finalIdx), ...
        aneesTime(:,1), ...
        meanANEES_post, ...
        meanBeta_post, ...
        betaMean(:, finalIdx), ...
        'VariableNames', { ...
            'Algorithm', ...
            'StateRMSE_postBurnIn', ...
            'ObservedStateRMSE_postBurnIn', ...
            'UnobservedStateRMSE_postBurnIn', ...
            'StateRMSE_final', ...
            'ObservedStateRMSE_final', ...
            'UnobservedStateRMSE_final', ...
            'ANEES_t0', ...
            'MeanANEES_postBurnIn', ...
            'MeanBeta_postBurnIn', ...
            'FinalBeta'});
    results.algs                   = algs;
    results.algNames               = algNames;
    results.stateRMSE              = stateRMSE;
    results.obsRMSE                = obsRMSE;
    results.unobsRMSE              = unobsRMSE;
    results.aneesTime              = aneesTime;
    results.betaMean               = betaMean;
    results.summaryTable           = summaryTable;
    results.finalTrialVisualization = finalTrialVisualization;
end

function trialResults = run_single_trial(params, algs, trial)
    rng(params.seed + trial, 'twister');

    n  = params.n;
    Ne = params.Ne;
    T  = params.numCycles;
    obsIdx = params.obsIndices(:);
    m  = numel(obsIdx);

    % Shared truth and shared Gaussian draws for all algorithms.
    xTrue = spinup_truth(params);
    initGauss = randn(n, Ne);

    % Shared randomness for fairness.
    obsNoise      = randn(m, T);
    measNoiseStd  = randn(m, Ne, T);   % perturbed observations when used

    nAlg = numel(algs);
    Xalg = cell(nAlg,1);
    fstate = cell(nAlg,1);
    S0 = (params.initStd^2) * eye(n);
    for a = 1:nAlg
        Xalg{a}   = sample_matrix_with_correction(xTrue, S0, initGauss, false);
        fstate{a} = initialize_filter_state(algs(a));
    end

    xTrueHist = zeros(n, T+1);
    xTrueHist(:,1) = xTrue;
    xHatHist  = zeros(n, T+1, nAlg);
    betaHist  = nan(nAlg, T+1);
    neesTime  = nan(nAlg, T+1);

    stateErr  = zeros(nAlg, T+1);
    obsErr    = zeros(nAlg, T+1);
    unobsErr  = zeros(nAlg, T+1);

    for a = 1:nAlg
        xHatHist(:,1,a) = mean(Xalg{a}, 2);
        betaHist(a,1)   = fstate{a}.beta;
        neesTime(a,1)   = compute_nees_from_ensemble(Xalg{a}, xTrue);
        [stateErr(a,1), obsErr(a,1), unobsErr(a,1)] = compute_errors(xHatHist(:,1,a), xTrue, obsIdx, n);
    end

    for k = 1:T
        % Shared truth and observations.
        xTrue = forecast_l96_state(xTrue, params.obsGap, params);
        yObs  = observation_function(xTrue, params) + params.obsStd * obsNoise(:,k);
        R     = (params.obsStd^2) * eye(m);

        for a = 1:nAlg
            para = algs(a);
            Xf = forecast_l96_ensemble(Xalg{a}, params.obsGap, params);
            Xf = inflate_ensemble(Xf, para.inflation);

            randInfo.measStd    = measNoiseStd(:,:,k);

            switch para.family
                case 'stochastic_enkf'
                    [Xa, fstate{a}] = analysis_stochastic_enkf_general(Xf, yObs, R, params, para, fstate{a}, randInfo);
                case 'etkf'
                    [Xa, fstate{a}] = analysis_etkf_general(Xf, yObs, R, params, para, fstate{a});
                otherwise
                    error('Unknown algorithm family.');
            end

            Xalg{a} = Xa;
            xHat = mean(Xa, 2);
            xHatHist(:,k+1,a) = xHat;
            betaHist(a,k+1)   = fstate{a}.beta;
            neesTime(a,k+1)   = compute_nees_from_ensemble(Xa, xTrue);
            [stateErr(a,k+1), obsErr(a,k+1), unobsErr(a,k+1)] = compute_errors(xHat, xTrue, obsIdx, n);
        end

        xTrueHist(:,k+1) = xTrue;
    end

    trialResults.stateErr = stateErr;
    trialResults.obsErr   = obsErr;
    trialResults.unobsErr = unobsErr;
    trialResults.neesTime = neesTime;
    trialResults.betaHist = betaHist;

    visualization = struct();
    visualization.xTrueHist  = xTrueHist;
    visualization.xHatHist   = xHatHist;
    visualization.algNames   = {algs.label};
    visualization.obsIndices = obsIdx;
    trialResults.visualization = visualization;
end

function fstate = initialize_filter_state(para)
    fstate.beta   = para.beta0;
    fstate.epsBar = NaN;
end

function [Xa, fstate] = analysis_stochastic_enkf_general(Xf, yObs, R, params, para, fstate, randInfo)
    [xbarf, A] = state_mean_anomalies(Xf);
    [Yf, ybarf, Y, df] = measurement_stats(Xf, params, xbarf);

    betaUsed = fstate.beta;
    Ne = size(Xf,2);
    Pxyf = (A*Y.')/(Ne-1);
    Sf   = (Y*Y.')/(Ne-1) + betaUsed*(df*df.') + R;
    Sf   = symmetrize_psd(Sf, 1e-12);

    v = yObs - ybarf;
    K = Pxyf / Sf;
    xbaru = xbarf + K*v;

    if ~para.recalibrate
        Rcomp_f = R + betaUsed*(df*df.');
        Rcomp_f = symmetrize_psd(Rcomp_f, 1e-12);
        Xa = perturbed_observation_update_linear( ...
            Xf, Yf, yObs, K, Rcomp_f, randInfo.measStd, para.sampleCorrection);
    else
        Xfnew = recenter_ensemble_linear(Xf, xbaru);
        [Zfnew, ~, Z, drc] = measurement_stats(Xfnew, params, xbaru);

        Rcomp_rc = R + betaUsed*(drc*drc.');
        Rcomp_rc = symmetrize_psd(Rcomp_rc, 1e-12);

        XaTmp = perturbed_observation_update_linear( ...
            Xfnew, Zfnew, yObs, K, Rcomp_rc, randInfo.measStd, para.sampleCorrection);
        Xa = recenter_ensemble_linear(XaTmp, xbaru);

        Pf    = (A*A.')/(Ne-1);
        Pxyrc = (A*Z.')/(Ne-1);
        Src   = (Z*Z.')/(Ne-1) + Rcomp_rc;
        Src   = symmetrize_psd(Src, 1e-12);


        Ptarget = Pf + K*Src*K.' - K*Pxyrc.' - Pxyrc*K.';
        Ptarget = symmetrize_psd(Ptarget, 1e-12);

        if trace(Ptarget) > trace(Pf)
            Xa = Xf;
        end
    end

    epsilon = v.' * (Sf \ v);
    fstate  = update_beta_state(fstate, para, epsilon, numel(yObs));
end

function Xa = perturbed_observation_update_linear(Xbase, Ybase, yObs, K, R, measStd, applyMeasCorrection)
    if nargin < 7
        applyMeasCorrection = false;
    end

    Ne = size(Xbase,2);
    noiseMat = sample_matrix_with_correction(zeros(numel(yObs),1), R, measStd, applyMeasCorrection);
    D = repmat(yObs, 1, Ne) + noiseMat;
    Xa = Xbase + K * (D - Ybase);
end

function Xout = recenter_ensemble_linear(Xin, xTarget)
    xNow = mean(Xin, 2);
    Xout = bsxfun(@plus, Xin, xTarget - xNow);
end

function [Xa, fstate] = analysis_etkf_general(Xf, yObs, R, params, para, fstate)
    [xbarf, A] = state_mean_anomalies(Xf);
    [~, ybarf, Y, df] = measurement_stats(Xf, params, xbarf);

    betaUsed = fstate.beta;
    Ne = size(Xf,2);

    Sens = Y*Y.' + (Ne-1) * (betaUsed*(df*df.') + R);
    Sens = symmetrize_psd(Sens, 1e-12);

    Pxyf = (A*Y.')/(Ne-1);
    Sf   = Sens/(Ne-1);
    v    = yObs - ybarf;
    K    = Pxyf / Sf;
    xbaru = xbarf + K*v;

    if para.recalibrate
        Xrc = bsxfun(@plus, xbaru, A);
        [~, ~, Z, drc] = measurement_stats(Xrc, params, xbaru);
        Pxyrc = (A*Z.')/(Ne-1);
        Gamma = Z*Z.' + (Ne-1) * (betaUsed*(drc*drc.') + R);
    else
        Z     = Y;
        Pxyrc = Pxyf;
        Gamma = Sens;
    end

    Gamma = symmetrize_psd(Gamma, 1e-12);

    BY = Sens \ Y;
    BZ = Sens \ Z;
    BG_BY = Sens \ (Gamma * BY);
    M = eye(Ne) - Y.'*BZ - Z.'*BY + Y.'*BG_BY;
    M = symmetrize_psd(M, 1e-12);

    Pf = (A*A.')/(Ne-1);
    Src = Gamma/(Ne-1);
    Ptarget = Pf + K*Src*K.' - K*Pxyrc.' - Pxyrc*K.';
    Ptarget = symmetrize_psd(Ptarget, 1e-12);

    if para.recalibrate && trace(Ptarget) > trace(Pf)
        Xa = Xf;
    else
        T = symmetric_matrix_sqrt(M);
        Aa = A * T;
        Xa = bsxfun(@plus, xbaru, Aa);
    end

    epsilon = v.' * (Sf \ v);
    fstate  = update_beta_state(fstate, para, epsilon, numel(yObs));
end

function Xa = analysis_stochastic_enkf_conventional(Xf, yObs, R, params, measStd, applyMeasCorrection)
    if nargin < 6
        applyMeasCorrection = false;
    end

    [~, A] = state_mean_anomalies(Xf);
    [Yf, ~, Y] = predicted_measurement_stats(Xf, params);

    Ne  = size(Xf,2);
    Pxy = (A*Y.')/(Ne-1);
    Pyy = (Y*Y.')/(Ne-1) + R;
    Pyy = symmetrize_psd(Pyy, 1e-12);

    K = Pxy / Pyy;
    noiseMat = sample_matrix_with_correction(zeros(numel(yObs),1), R, measStd, applyMeasCorrection);
    D = repmat(yObs, 1, Ne) + noiseMat;
    Xa = Xf + K * (D - Yf);
end

function fstate = update_beta_state(fstate, para, epsilon, m)
    tauEff = effective_tau(para, m);
    if isnan(fstate.epsBar)
        fstate.epsBar = tauEff;
    end

    fstate.epsBar = para.lambda * fstate.epsBar + (1-para.lambda) * epsilon;
    betaNew = fstate.beta + para.mu * (fstate.epsBar - tauEff);
    betaNew = min(max(betaNew, para.betamin), para.betamax);
    fstate.beta = betaNew;
end

function tf = is_conventional_case(para)
    tf = (~para.recalibrate) && para.beta0 == 0 && para.betamin == 0 && para.betamax == 0;
end

function tauEff = effective_tau(para, m)
    if isa(para.tau, 'function_handle')
        tauEff = para.tau(m);
    elseif isscalar(para.tau) && para.tau <= 1
        tauEff = para.tau * m;
    else
        tauEff = para.tau;
    end
end

function x = spinup_truth(params)
    x = params.F * ones(params.n,1);
    x = x + randn(params.n,1);
    for k = 1:params.spinupSteps
        x = l96_rk4_step(x, params.dt, params.F);
    end
end

function xOut = forecast_l96_state(x, nSteps, params)
    xOut = x;
    for kk = 1:nSteps
        xOut = l96_rk4_step(xOut, params.dt, params.F);
    end
end

function Xout = forecast_l96_ensemble(X, nSteps, params)
    Xout = X;
    for kk = 1:nSteps
        for j = 1:size(Xout,2)
            Xout(:,j) = l96_rk4_step(Xout(:,j), params.dt, params.F);
        end
    end
end

function xnext = l96_rk4_step(x, dt, F)
    k1 = l96_rhs(x, F);
    k2 = l96_rhs(x + 0.5*dt*k1, F);
    k3 = l96_rhs(x + 0.5*dt*k2, F);
    k4 = l96_rhs(x + dt*k3, F);
    xnext = x + (dt/6) * (k1 + 2*k2 + 2*k3 + k4);
end

function dx = l96_rhs(x, F)
    xp1 = circshift(x, -1);
    xm1 = circshift(x,  1);
    xm2 = circshift(x,  2);
    dx = (xp1 - xm2) .* xm1 - x + F;
end

function y = observation_function(x, params)
    y = x(params.obsIndices).^2;
end

function X = inflate_ensemble(X, inflation)
    if inflation == 1
        return;
    end
    [xbar, A] = state_mean_anomalies(X);
    X = bsxfun(@plus, xbar, sqrt(inflation) * A);
end

function [Yf, ybar, Y] = predicted_measurement_stats(X, params)
    m  = numel(params.obsIndices);
    Ne = size(X,2);
    Yf = zeros(m, Ne);
    for j = 1:Ne
        Yf(:,j) = observation_function(X(:,j), params);
    end
    ybar = mean(Yf, 2);
    Y = bsxfun(@minus, Yf, ybar);
end

function [Yf, ybar, Y, d] = measurement_stats(X, params, xbar)
    if nargin < 3 || isempty(xbar)
        xbar = mean(X, 2);
    end
    [Yf, ybar, Y] = predicted_measurement_stats(X, params);
    yAtMean = observation_function(xbar, params);
    d = yAtMean - ybar;
end

function [xbar, A] = state_mean_anomalies(X)
    xbar = mean(X, 2);
    A = bsxfun(@minus, X, xbar);
end

function A = sample_anomalies_from_cov(P, Ne, G)
    P = symmetrize_psd(P, 1e-12);
    [V,D] = eig(P);
    lam = max(real(diag(D)), 0);
    idx = lam > 1e-12;

    if ~any(idx)
        A = zeros(size(P,1), Ne);
        return;
    end

    lam = lam(idx);
    L = V(:,idx) * diag(sqrt(lam));
    r = size(L,2);

    G = G(1:r,:);
    G = bsxfun(@minus, G, mean(G,2));
    C = (G*G.')/(Ne-1);
    C = symmetrize_psd(C, 1e-12);

    [Vc,Dc] = eig(C);
    dc = max(real(diag(Dc)), 1e-12);
    Cinvhalf = Vc * diag(1./sqrt(dc)) * Vc.';
    W = Cinvhalf * G;

    A = L * W;
end

function X = sample_matrix_with_correction(mu, S, G, doCorrection)
    if nargin < 4
        doCorrection = false;
    end

    mu = mu(:);
    S = symmetrize_psd(S, 0);
    L = chol_psd(S);
    X = bsxfun(@plus, mu, L * G);

    if doCorrection
        X = apply_scalar_mahalanobis_correction(X, mu, S);
    end
end

function Xc = apply_scalar_mahalanobis_correction(X, mu, S)
    mu = mu(:);
    [n, Ne] = size(X);
    if n == 0 || Ne <= 1
        Xc = X;
        return;
    end

    xbar = mean(X, 2);
    A = bsxfun(@minus, X, xbar);
    Shat = (A*A.')/(Ne-1);

    S = symmetrize_psd(S, 0);
    Sinv = pinv(S);
    rankS = rank(S, 1e-10);
    denom = real(trace(Sinv * Shat));

    if rankS <= 0 || denom <= 1e-15
        Xc = repmat(mu, 1, Ne);
        return;
    end

    alpha = sqrt(rankS / denom);
    Xc = bsxfun(@plus, mu, alpha * A);
end

function L = chol_psd(S)
    S = symmetrize_psd(S, 0);
    [V,D] = eig(S);
    lam = max(real(diag(D)), 0);
    L = V * diag(sqrt(lam));
end

function S = symmetric_matrix_sqrt(M)
    M = symmetrize_psd(M, 1e-12);
    [V,D] = eig(M);
    lam = max(real(diag(D)), 0);
    S = V * diag(sqrt(lam)) * V.';
    S = 0.5 * (S + S.');
end

function M = symmetrize_psd(M, floorVal)
    if nargin < 2
        floorVal = 0;
    end
    M = 0.5 * (M + M.');
    [V,D] = eig(M);
    lam = real(diag(D));
    lam(lam < floorVal) = floorVal;
    M = V * diag(lam) * V.';
    M = 0.5 * (M + M.');
end

function [stateErr, obsErr, unobsErr] = compute_errors(xHat, xTrue, obsIdx, n)
    err = xHat - xTrue;
    stateErr = norm(err) / sqrt(n);

    maskObs = false(n,1);
    maskObs(obsIdx) = true;
    maskUnobs = ~maskObs;

    if any(maskObs)
        obsErr = norm(err(maskObs)) / sqrt(sum(maskObs));
    else
        obsErr = NaN;
    end

    if any(maskUnobs)
        unobsErr = norm(err(maskUnobs)) / sqrt(sum(maskUnobs));
    else
        unobsErr = NaN;
    end
end

function nees = compute_nees_from_ensemble(X, xTrue)
    Ne = size(X, 2);
    nx = size(X, 1);

    xHat = mean(X, 2);
    [~, A] = state_mean_anomalies(X);
    Pstate = (A*A.')/(Ne-1);

    % Use covariance of the reported estimate xHat = mean(X,2).
    Pmean = symmetrize_psd(Pstate, 1e-10);

    err = xHat - xTrue;
    nees = real(err.' * (Pmean \ err)) / nx;
end


function plot_noise_sweep_results(sweep)
    x = sweep.noiseScales;
    algNames = sweep.algNames;
    nAlg = numel(algNames);
    fs = 12;

    fig = create_sized_figure('Lorenz-96 measurement-noise sweep', [100, 100, 560, 300]);
    hold on;

    legendHandles = gobjects(nAlg,1);
    for a = 1:nAlg
        [c, ls] = get_compare_style(a, nAlg);
        h = loglog(x, sweep.stateRMSE_post(a,:), 'LineWidth', 1.3, ...
            'LineStyle', ls, 'Color', c, 'DisplayName', algNames{a});
        legendHandles(a) = h;
    end
    set(gca, 'XScale', 'log', 'YScale', 'log', 'FontSize', fs);
    xlabel('Measurement-noise scale factor', 'FontSize', fs);
    ylabel('State RMSE', 'FontSize', fs);
    %title('Full state', 'FontSize', fs);
    grid on;

    lgd = legend(legendHandles, algNames, 'Location', 'eastoutside', ...
        'FontSize', fs); %#ok<NASGU>
    set(findall(fig, '-property', 'FontSize'), 'FontSize', fs);

    save_figure_local(fig, 'run_enkf_l96_noise_sweep_fig1');
end

function plot_results(results, params)
    t = 0:params.numCycles;
    algNames = results.algNames;
    nAlg = numel(algNames);
    C = turbo(nAlg+6);
    fs = 12;   % font size

    figure('Color','w','Name','Lorenz-96 nonlinear observation comparison');
    tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

    %------------------ Full state ------------------%
    nexttile;
    hold on;
    for i = 1:nAlg
        if i <= nAlg/2
            plot(t, results.stateRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(i,:), 'DisplayName', algNames{i});
        else
            plot(t, results.stateRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(nAlg*1.5+6-i,:), 'DisplayName', algNames{i});
        end
    end
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Assimilation cycle', 'FontSize', fs);
    ylabel('State RMSE', 'FontSize', fs);
    xlim([0 120]);
    title('Full state', 'FontSize', fs);
    grid on;

    %------------------ Observed components ------------------%
    nexttile;
    hold on;
    for i = 1:nAlg
        if i <= nAlg/2
            plot(t, results.obsRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(i,:), 'DisplayName', algNames{i});
        else
            plot(t, results.obsRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(nAlg*1.5+7-i,:), 'DisplayName', algNames{i});
        end
    end
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Assimilation cycle', 'FontSize', fs);
    ylabel('Observed-state RMSE', 'FontSize', fs);
    xlim([0 120]);
    title('Observed components', 'FontSize', fs);
    grid on;

    %------------------ Unobserved components ------------------%
    nexttile;
    hold on;
    for i = 1:nAlg
        if i <= nAlg/2
            plot(t, results.unobsRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(i,:), 'DisplayName', algNames{i});
        else
            plot(t, results.unobsRMSE(i,:), 'LineWidth', 1.3, ...
                'Color', C(nAlg*1.5+7-i,:), 'DisplayName', algNames{i});
        end
    end
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Assimilation cycle', 'FontSize', fs);
    ylabel('Unobserved-state RMSE', 'FontSize', fs);
    xlim([0 120]);
    title('Unobserved components', 'FontSize', fs);
    grid on;

    %------------------ ANEES ------------------%
    nexttile;
    hold on;
    for i = 1:nAlg
        if i <= nAlg/2
            plot(t, results.aneesTime(i,:), 'LineWidth', 1.3, ...
                'Color', C(i,:), 'DisplayName', algNames{i});
        else
            plot(t, results.aneesTime(i,:), 'LineWidth', 1.3, ...
                'Color', C(nAlg*1.5+7-i,:), 'DisplayName', algNames{i});
        end
    end
    yline(1, 'k--', 'LineWidth', 1.0, 'DisplayName', 'ANEES = 1');
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Assimilation cycle', 'FontSize', fs);
    ylabel('ANEES', 'FontSize', fs);
    xlim([0 120]);
    title('Average NEES', 'FontSize', fs);
    grid on;

    lgd = legend('Location','eastoutside', 'FontSize', fs);
    lgd.Layout.Tile = 'east';
end

function plot_final_state_comparison(results, ~)
    vis = results.finalTrialVisualization;
    if isempty(vis)
        return;
    end

    xTrueHist = vis.xTrueHist;
    xHatHist  = vis.xHatHist;
    algNames  = vis.algNames;
    xTrueFinal = xTrueHist(:,end);

    idxStoch = 1:4;
    idxETKF  = 5:8;
    C = parula(4);
    n = size(xTrueHist, 1);

    figure('Color','w','Name','Final Monte Carlo trial: final state comparison');
    tiledlayout(1,3,'Padding','compact','TileSpacing','compact');

    legendHandles = gobjects(0);
    legendNames   = {};

    nexttile;
    hold on;
    hTrue = plot(1:n, xTrueFinal, 'k-', 'LineWidth', 1.8, 'DisplayName', 'Truth');
    for j = 1:numel(idxStoch)
        a = idxStoch(j);
        h = plot(1:n, xHatHist(:,end,a), '-', 'LineWidth', 1.3, ...
            'Color', C(j,:), 'DisplayName', algNames{a});
        legendHandles(end+1) = h; %#ok<AGROW>
        legendNames{end+1} = algNames{a}; %#ok<AGROW>
    end
    xlabel('State index i');
    ylabel('x_i');
    title('Stochastic EnKF variants');
    grid on;

    nexttile;
    hold on;
    plot(1:n, xTrueFinal, 'k-', 'LineWidth', 1.8, 'DisplayName', 'Truth');
    for j = 1:numel(idxETKF)
        a = idxETKF(j);
        plot(1:n, xHatHist(:,end,a), '-', 'LineWidth', 1.3, ...
            'Color', C(j,:), 'DisplayName', algNames{a});
    end
    xlabel('State index i');
    ylabel('x_i');
    title('ETKF variants');
    grid on;

    nexttile;
    axis off;
    hold on;
    legendHandles2 = [hTrue, legendHandles];
    legendNames2   = [{'Truth'}, legendNames];
    legend(legendHandles2, legendNames2, 'Location', 'best', 'Box', 'off');
end


function [c, ls] = get_compare_style(i, nAlg)
    C = turbo(nAlg + 6);
    if i <= nAlg/2
        idx = i;
    else
        idx = round(nAlg*1.5 + 7 - i);
    end
    idx = max(1, min(size(C,1), idx));
    c = C(idx,:);
    ls = '-';
end

function fig = create_sized_figure(figName, position)
    fig = figure('Color','w', 'Name', figName, ...
        'Units', 'pixels', 'Position', position, ...
        'PaperPositionMode', 'auto');
end

function save_figure_local(fig, baseName)
    drawnow;
    outPath = fullfile(pwd, [baseName '.jpg']);
    try
        exportgraphics(fig, outPath, 'Resolution', 600);
    catch
        print(fig, outPath, '-djpeg', '-r600');
    end
end
