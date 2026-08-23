%This code takes about 40 minutes to run. If you want to decrease the
%runtime, adjust params.numTrials
function results = run_enkf_slam_compare_paper(params)
%RUN_ENKF_SLAM_COMPARE_PAPER
% Compare stochastic EnKF and ETKF variants on a feature-based SLAM problem
% with nonlinear range-bearing measurements.
%
% Benchmark inspiration:
%   Fabian Sigges, Christoph Rauterberg, Marcus Baum, and Uwe D. Hanebeck,
%   "An Ensemble Kalman Filter for Feature-Based SLAM with Unknown
%   Associations," FUSION 2018.
%
% What is replicated here:
%   - velocity-based robot motion
%   - nonlinear range-bearing measurements
%   - sensor range r_max = 30
%   - ensemble size N = 100
%   - a circular-walk style experiment with many landmarks
%
% Important modeling choice:
%   To isolate the effect of the EnKF/ETKF update rules, this benchmark
%   assumes known landmark correspondence and uses a fixed-size SLAM state
%   [robot pose; landmark map]. This intentionally removes the paper's
%   separate data-association/birth-death logic from the comparison.
%
% Algorithms:
%   1) Stoch EnKF
%   2) Stoch EnKF + I1
%   3) Stoch EnKF + I1+I2
%   4) ETKF
%   5) ETKF + I1
%   6) ETKF + I1+I2
%
% I1: recalibration + conditional back-out
% I2: covariance compensation with online beta adaptation
%
% Output:
%   results struct with time-series RMSE, summary table, and visualization.
%
% Example:
%   results = run_enkf_slam_compare_paper();

    if nargin < 1 || isempty(params)
        params = default_params_compare();
    end

    results = compare_filters_mc(params);
    plot_results(results, params);
    plot_final_trial(results, params);
end

function params = default_params_compare()
    params.seed                = 1;

    % Robot/world model inspired by Sigges et al. (FUSION 2018), Fig. 5.
    params.numLandmarks        = 150;
    params.worldHalfWidth      = 90;
    params.numSteps            = 50;
    params.dt                  = 1.0;
    params.sensorRange         = 30.0;
    params.Ne                  = 100;

    % True motion command: near-circular walk.
    params.vCmd                = 8;
    params.alphaCmd            = 2*pi/params.numSteps;

    % Paper-inspired noise scale from Fig. 5.
    params.procStdRobot        = [1.0; 1.0; 0.1]/10;
    params.obsStdRange         = 1.0/10;
    params.obsStdBearing       = 0.1/10;

    % Initial prior uncertainty for the full SLAM state.
    params.initRobotStd        = [2.0; 2.0; deg2rad(15.0)];
    params.initLandmarkStd     = 8.0;

    % Base settings for the algorithm suite.
    params.inflation           = 1.05;
    params.beta0               = 2.0;
    params.lambda              = 0.90;
    params.tau                 = 1;   % interpreted as tau_eff = tau * m
    params.mu                  = 0.10;
    params.betamin             = 0.0;
    params.betamax             = 1e6;

    % Monte Carlo.
    params.numTrials           = 1000;     % increase if you want tighter curves
    params.evalBurnIn          = 10;

    % Visualization.
    params.saveFigures         = true;
    params.figurePrefix        = 'run_enkf_slam_compare_paper';
end

function algs = build_algorithm_configs(params)
    baseInfl = params.inflation;

    proto = make_alg_config('', '', 1, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs  = repmat(proto, 8, 1);

    algs(1) = make_alg_config('stochastic_enkf', 'Stoch EnKF', ...
        baseInfl, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(2) = make_alg_config('stochastic_enkf', 'Stoch EnKF + I1', ...
        baseInfl, true, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(3) = make_alg_config('stochastic_enkf', 'Stoch EnKF + I1+I2', ...
        1.0, true, params.beta0, params.lambda, params.tau, params.mu, params.betamin, params.betamax);

    algs(4) = make_alg_config('etkf', 'ETKF', ...
        baseInfl, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(5) = make_alg_config('etkf', 'ETKF + I1', ...
        baseInfl, true, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(6) = make_alg_config('etkf', 'ETKF + I1+I2', ...
        1.0, true, params.beta0, params.lambda, params.tau, params.mu, params.betamin, params.betamax);

    % Conventional baseline at two further fixed inflation factors, to show
    % that rho = 1.05 used above is the tuned optimum rather than an
    % arbitrary choice.
    algs(7) = make_alg_config('stochastic_enkf', 'Stoch EnKF rho=1.0', ...
        1.0, false, 0, params.lambda, params.tau, params.mu, 0, 0);
    algs(8) = make_alg_config('stochastic_enkf', 'Stoch EnKF rho=1.1', ...
        1.1, false, 0, params.lambda, params.tau, params.mu, 0, 0);
end

function alg = make_alg_config(family, label, inflation, recalibrate, beta0, lambda, tau, mu, betamin, betamax)
    alg.family      = family;
    alg.label       = label;
    alg.inflation   = inflation;
    alg.recalibrate = recalibrate;
    alg.beta0       = beta0;
    alg.lambda      = lambda;
    alg.tau         = tau;
    alg.mu          = mu;
    alg.betamin     = betamin;
    alg.betamax     = betamax;
end

function results = compare_filters_mc(params)
    algs     = build_algorithm_configs(params);
    algNames = {algs.label};
    nAlg     = numel(algs);
    T        = params.numSteps;

    robotRMSE_sq    = zeros(nAlg, T+1);
    landmarkRMSE_sq = zeros(nAlg, T+1);
    stateRMSE_sq    = zeros(nAlg, T+1);
    betaSum         = zeros(nAlg, T+1);

    finalTrialVisualization = struct();

    for trial = 1:params.numTrials
        trialResults = run_single_trial(params, algs, trial);

        robotRMSE_sq    = robotRMSE_sq    + trialResults.robotErr.^2;
        landmarkRMSE_sq = landmarkRMSE_sq + trialResults.landmarkErr.^2;
        stateRMSE_sq    = stateRMSE_sq    + trialResults.stateErr.^2;
        betaSum         = betaSum         + trialResults.betaHist;

        if trial == params.numTrials
            finalTrialVisualization = trialResults.visualization;
        end
    end

    robotRMSE    = sqrt(robotRMSE_sq    / params.numTrials);
    landmarkRMSE = sqrt(landmarkRMSE_sq / params.numTrials);
    stateRMSE    = sqrt(stateRMSE_sq    / params.numTrials);
    betaMean     = betaSum / params.numTrials;

    errIdx = (params.evalBurnIn + 2):(T + 1);
    if isempty(errIdx)
        errIdx = T + 1;
    end

    robotRMSE_post = sqrt(sum(robotRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));
    landmarkRMSE_post = sqrt(sum(landmarkRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));
    stateRMSE_post = sqrt(sum(stateRMSE_sq(:, errIdx), 2) / ...
        (params.numTrials * numel(errIdx)));

    finalIdx = T + 1;
    summaryTable = table(algNames(:), ...
        robotRMSE_post, ...
        landmarkRMSE_post, ...
        stateRMSE_post, ...
        robotRMSE(:, finalIdx), ...
        landmarkRMSE(:, finalIdx), ...
        stateRMSE(:, finalIdx), ...
        mean(betaMean(:, errIdx), 2), ...
        betaMean(:, finalIdx), ...
        'VariableNames', { ...
            'Algorithm', ...
            'RobotRMSE_postBurnIn', ...
            'LandmarkRMSE_postBurnIn', ...
            'StateRMSE_postBurnIn', ...
            'RobotRMSE_final', ...
            'LandmarkRMSE_final', ...
            'StateRMSE_final', ...
            'MeanBeta_postBurnIn', ...
            'FinalBeta'});

    results.algs                    = algs;
    results.algNames                = algNames;
    results.robotRMSE               = robotRMSE;
    results.landmarkRMSE            = landmarkRMSE;
    results.stateRMSE               = stateRMSE;
    results.betaMean                = betaMean;
    results.summaryTable            = summaryTable;
    results.finalTrialVisualization = finalTrialVisualization;
end

function trialResults = run_single_trial(params, algs, trial)
    rng(params.seed + trial, 'twister');

    M  = params.numLandmarks;
    n  = 3 + 2*M;
    Ne = params.Ne;
    T  = params.numSteps;

    [xTrue0, uHist, landmarksTrue] = build_truth_and_controls(params);

    % Shared randomness across algorithms for fairness.
    initGauss       = randn(n, Ne);
    truthProcStd    = randn(3, T);
    ensProcStd      = randn(3, Ne, T);

    % Initial full-state prior around the truth.
    P0 = blkdiag(diag(params.initRobotStd.^2), ...
         kron(eye(M), (params.initLandmarkStd^2) * eye(2)));

    nAlg = numel(algs);
    Xalg = cell(nAlg,1);
    fstate = cell(nAlg,1);

    for a = 1:nAlg
        Xalg{a}   = sample_matrix_with_correction(xTrue0, P0, initGauss, false);
        Xalg{a}(3,:) = wrap_angle(Xalg{a}(3,:));
        fstate{a} = initialize_filter_state(algs(a));
    end

    xTrue = xTrue0;
    xTrueHist = zeros(n, T+1);
    xTrueHist(:,1) = xTrue;

    xHatHist = zeros(n, T+1, nAlg);
    betaHist = nan(nAlg, T+1);

    robotErr    = zeros(nAlg, T+1);
    landmarkErr = zeros(nAlg, T+1);
    stateErr    = zeros(nAlg, T+1);

    for a = 1:nAlg
        xHatHist(:,1,a) = state_mean(Xalg{a});
        betaHist(a,1)   = fstate{a}.beta;
        [robotErr(a,1), landmarkErr(a,1), stateErr(a,1)] = ...
            compute_errors(xHatHist(:,1,a), xTrue, M);
    end

    for k = 1:T
        uk = uHist(:,k);
        Q  = diag(params.procStdRobot.^2);

        % Propagate truth.
        qTrue = chol_psd(Q) * truthProcStd(:,k);
        xTrue = forecast_slam_state(xTrue, uk, qTrue, params);
        xTrueHist(:,k+1) = xTrue;

        % Visible landmarks and shared observations.
        visIdx = visible_landmarks(xTrue, params);
        [yObs, R, measStdMatrix] = generate_measurement(xTrue, visIdx, params);

        for a = 1:nAlg
            para = algs(a);

            % Forecast.
            Xf = forecast_slam_ensemble(Xalg{a}, uk, ensProcStd(:,:,k), params);
            Xf = inflate_ensemble(Xf, para.inflation);

            if isempty(visIdx)
                Xa = Xf;
                % beta is unchanged when there is no measurement update.
            else
                randInfo.measStdMatrix = measStdMatrix;
                randInfo.visIdx        = visIdx;

                switch para.family
                    case 'stochastic_enkf'
                        [Xa, fstate{a}] = analysis_stochastic_enkf_general( ...
                            Xf, yObs, R, visIdx, params, para, fstate{a}, randInfo);
                    case 'etkf'
                        [Xa, fstate{a}] = analysis_etkf_general( ...
                            Xf, yObs, R, visIdx, params, para, fstate{a});
                    otherwise
                        error('Unknown algorithm family.');
                end
            end

            Xa(3,:) = wrap_angle(Xa(3,:));
            Xalg{a} = Xa;
            xHat = state_mean(Xa);
            xHatHist(:,k+1,a) = xHat;
            betaHist(a,k+1)   = fstate{a}.beta;
            [robotErr(a,k+1), landmarkErr(a,k+1), stateErr(a,k+1)] = ...
                compute_errors(xHat, xTrue, M);
        end
    end

    trialResults.robotErr    = robotErr;
    trialResults.landmarkErr = landmarkErr;
    trialResults.stateErr    = stateErr;
    trialResults.betaHist    = betaHist;

    visualization = struct();
    visualization.xTrueHist   = xTrueHist;
    visualization.xHatHist    = xHatHist;
    visualization.algNames    = {algs.label};
    visualization.landmarks   = landmarksTrue;
    trialResults.visualization = visualization;
end

function [x0, uHist, landmarks] = build_truth_and_controls(params)
    M = params.numLandmarks;
    T = params.numSteps;

    landmarks = (2*rand(2, M) - 1) * params.worldHalfWidth;

    % Circular-walk initial pose.
    radius  = params.vCmd / max(params.alphaCmd, 1e-6);
    x0_robot = [radius; 0; pi/2];

    x0 = [x0_robot; landmarks(:)];

    uHist = repmat([params.vCmd; params.alphaCmd], 1, T);
end

function idx = visible_landmarks(xTrue, params)
    landmarks = reshape(xTrue(4:end), 2, []);
    dx = landmarks(1,:) - xTrue(1);
    dy = landmarks(2,:) - xTrue(2);
    r  = sqrt(dx.^2 + dy.^2);
    idx = find(r <= params.sensorRange);
end

function [yObs, R, measStdMatrix] = generate_measurement(xTrue, visIdx, params)
    yTrue = observation_function(xTrue, visIdx);
    m = numel(yTrue);
    if m == 0
        yObs = zeros(0,1);
        R = zeros(0,0);
        measStdMatrix = zeros(0,0);
        return;
    end

    sig = repmat([params.obsStdRange; params.obsStdBearing], numel(visIdx), 1);
    noise = sig .* randn(m,1);
    yObs = yTrue + noise;
    yObs(2:2:end) = wrap_angle(yObs(2:2:end));

    R = diag(sig.^2);
    measStdMatrix = randn(m, params.Ne);
end

function fstate = initialize_filter_state(para)
    fstate.beta   = para.beta0;
    fstate.epsBar = NaN;
end

function [Xa, fstate] = analysis_stochastic_enkf_general(Xf, yObs, R, visIdx, params, para, fstate, randInfo)
    [xbarf, A] = state_mean_anomalies(Xf);
    [Yf, ybarf, Y, df] = measurement_stats(Xf, visIdx, xbarf);

    betaUsed = fstate.beta;
    Ne = size(Xf,2);

    Pxyf = (A * Y.') / (Ne - 1);
    Sf   = (Y * Y.') / (Ne - 1) + betaUsed * (df * df.') + R;
    Sf   = symmetrize_psd(Sf, 1e-12);

    v = innovation_vector(yObs, ybarf);
    K = Pxyf / Sf;
    xbaru = xbarf + K * v;
    xbaru(3) = wrap_angle(xbaru(3));

    if ~para.recalibrate
        Xa = perturbed_observation_update_linear(Xf, Yf, yObs, K, R, randInfo.measStdMatrix);
    else
        Xfnew = recenter_ensemble(Xf, xbaru);
        [Zfnew, ~, Z, drc] = measurement_stats(Xfnew, visIdx, xbaru);

        Rcomp_rc = R + betaUsed*(drc*drc.');
        Rcomp_rc = symmetrize_psd(Rcomp_rc, 1e-12);

        XaTmp = perturbed_observation_update_linear( ...
            Xfnew, Zfnew, yObs, K, Rcomp_rc, randInfo.measStdMatrix);
        Xa = recenter_ensemble(XaTmp, xbaru);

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

    epsilon = real(v.' * (Sf \ v));
    fstate  = update_beta_state(fstate, para, epsilon, numel(yObs));
end

function [Xa, fstate] = analysis_etkf_general(Xf, yObs, R, visIdx, params, para, fstate)
    [xbarf, A] = state_mean_anomalies(Xf);
    [~, ybarf, Y, df] = measurement_stats(Xf, visIdx, xbarf);

    betaUsed = fstate.beta;
    Ne = size(Xf,2);

    Sens = Y * Y.' + (Ne - 1) * (betaUsed * (df * df.') + R);
    Sens = symmetrize_psd(Sens, 1e-12);

    Pxyf = (A * Y.') / (Ne - 1);
    Sf   = Sens / (Ne - 1);
    v    = innovation_vector(yObs, ybarf);
    K    = Pxyf / Sf;
    xbaru = xbarf + K * v;
    xbaru(3) = wrap_angle(xbaru(3));

    if para.recalibrate
        Xrc = recenter_ensemble(Xf, xbaru);
        [~, ~, Z, drc] = measurement_stats(Xrc, visIdx, xbaru);
        Pxyrc = (A * Z.') / (Ne - 1);
        Gamma = Z * Z.' + (Ne - 1) * (betaUsed * (drc * drc.') + R);
    else
        Z     = Y;
        Pxyrc = Pxyf;
        Gamma = Sens;
    end

    Gamma = symmetrize_psd(Gamma, 1e-12);

    BY = Sens \ Y;
    BZ = Sens \ Z;
    BG_BY = Sens \ (Gamma * BY);
    M = eye(Ne) - Y.' * BZ - Z.' * BY + Y.' * BG_BY;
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

    epsilon = real(v.' * (Sf \ v));
    fstate  = update_beta_state(fstate, para, epsilon, numel(yObs));
end

function Xa = perturbed_observation_update_linear(Xbase, Ybase, yObs, K, Rcov, measStdMatrix)
    m  = numel(yObs);
    Ne = size(Xbase,2);

    if m == 0
        Xa = Xbase;
        return;
    end

    L = chol_psd(symmetrize_psd(Rcov, 1e-12));
    noiseMat = L * measStdMatrix;

    D = repmat(yObs, 1, Ne) + noiseMat;
    D(2:2:end,:) = wrap_angle(D(2:2:end,:));

    innovMat = innovation_matrix(D, Ybase);
    Xa = Xbase + K * innovMat;
end

function Xout = recenter_ensemble(Xin, xTarget)
    xNow = state_mean(Xin);
    shift = xTarget - xNow;
    shift(3) = wrap_angle(shift(3));
    Xout = bsxfun(@plus, Xin, shift);
    Xout(3,:) = wrap_angle(Xout(3,:));
end

function fstate = update_beta_state(fstate, para, epsilon, m)
    tauEff = effective_tau(para, m);
    if isnan(fstate.epsBar)
        fstate.epsBar = tauEff;
    end

    fstate.epsBar = para.lambda * fstate.epsBar + (1 - para.lambda) * epsilon;
    betaNew = fstate.beta + para.mu * (fstate.epsBar - tauEff);
    betaNew = min(max(betaNew, para.betamin), para.betamax);
    fstate.beta = betaNew;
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

function xOut = forecast_slam_state(x, uk, q, params)
    xOut = x;
    theta = x(3);
    v = uk(1);
    alpha = uk(2);

    xOut(1) = x(1) + params.dt * v * cos(theta + alpha);
    xOut(2) = x(2) + params.dt * v * sin(theta + alpha);
    xOut(3) = wrap_angle(theta + alpha);

    xOut(1:3) = xOut(1:3) + q;
    xOut(3) = wrap_angle(xOut(3));
end

function Xout = forecast_slam_ensemble(X, uk, procStd, params)
    Xout = X;
    Qsqrt = chol_psd(diag(params.procStdRobot.^2));
    for j = 1:size(X,2)
        qj = Qsqrt * procStd(:,j);
        Xout(:,j) = forecast_slam_state(X(:,j), uk, qj, params);
    end
end

function y = observation_function(x, visIdx)
    if isempty(visIdx)
        y = zeros(0,1);
        return;
    end

    landmarks = reshape(x(4:end), 2, []);
    robot = x(1:3);

    nVis = numel(visIdx);
    y = zeros(2*nVis, 1);

    for ii = 1:nVis
        j = visIdx(ii);
        dx = landmarks(1,j) - robot(1);
        dy = landmarks(2,j) - robot(2);
        y(2*ii-1) = sqrt(dx^2 + dy^2);
        y(2*ii)   = wrap_angle(atan2(dy, dx) - robot(3));
    end
end

function X = inflate_ensemble(X, inflation)
    if inflation == 1
        return;
    end
    [xbar, A] = state_mean_anomalies(X);
    X = bsxfun(@plus, xbar, sqrt(inflation) * A);
    X(3,:) = wrap_angle(X(3,:));
end

function [Yf, ybar, Y] = predicted_measurement_stats(X, visIdx)
    m  = 2 * numel(visIdx);
    Ne = size(X,2);
    Yf = zeros(m, Ne);
    for j = 1:Ne
        Yf(:,j) = observation_function(X(:,j), visIdx);
    end
    [ybar, Y] = measurement_mean_anomalies(Yf);
end

function [Yf, ybar, Y, d] = measurement_stats(X, visIdx, xbar)
    if nargin < 3 || isempty(xbar)
        xbar = state_mean(X);
    end
    [Yf, ybar, Y] = predicted_measurement_stats(X, visIdx);
    yAtMean = observation_function(xbar, visIdx);
    d = innovation_vector(yAtMean, ybar);
end

function xbar = state_mean(X)
    xbar = mean(X, 2);
    xbar(3) = atan2(mean(sin(X(3,:))), mean(cos(X(3,:))));
end

function [xbar, A] = state_mean_anomalies(X)
    xbar = state_mean(X);
    A = bsxfun(@minus, X, xbar);
    A(3,:) = wrap_angle(X(3,:) - xbar(3));
end

function [ybar, Y] = measurement_mean_anomalies(Yf)
    if isempty(Yf)
        ybar = zeros(0,1);
        Y = zeros(size(Yf));
        return;
    end

    ybar = mean(Yf, 2);
    bearingRows = 2:2:size(Yf,1);
    if ~isempty(bearingRows)
        ybar(bearingRows) = atan2(mean(sin(Yf(bearingRows,:)), 2), ...
                                  mean(cos(Yf(bearingRows,:)), 2));
    end

    Y = bsxfun(@minus, Yf, ybar);
    if ~isempty(bearingRows)
        Y(bearingRows,:) = wrap_angle(bsxfun(@minus, Yf(bearingRows,:), ybar(bearingRows)));
    end
end

function innov = innovation_vector(y, yref)
    innov = y - yref;
    if ~isempty(innov)
        innov(2:2:end) = wrap_angle(innov(2:2:end));
    end
end

function InnovMat = innovation_matrix(Y1, Y2)
    InnovMat = Y1 - Y2;
    if ~isempty(InnovMat)
        InnovMat(2:2:end,:) = wrap_angle(InnovMat(2:2:end,:));
    end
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
    if isempty(M)
        return;
    end
    M = 0.5 * (M + M.');
    [V,D] = eig(M);
    lam = real(diag(D));
    lam(lam < floorVal) = floorVal;
    M = V * diag(lam) * V.';
    M = 0.5 * (M + M.');
end

function [robotErr, landmarkErr, stateErr] = compute_errors(xHat, xTrue, M)
    eRobot = xHat(1:2) - xTrue(1:2);
    eLmk   = xHat(4:end) - xTrue(4:end);
    eState = [xHat(1:2) - xTrue(1:2); wrap_angle(xHat(3) - xTrue(3)); eLmk];

    robotErr = norm(eRobot) / sqrt(2);
    landmarkErr = norm(eLmk) / sqrt(2*M);
    stateErr = norm(eState) / sqrt(numel(eState));
end

function ang = wrap_angle(ang)
    ang = mod(ang + pi, 2*pi) - pi;
end

function plot_results(results, params)
    t = 0:params.numSteps;
    algNames = results.algNames;
    nAlg = numel(algNames);
    fs = 12;

    fig = create_sized_figure('Feature-SLAM comparison', [100, 100, 650, 300]);
    tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

    nexttile;
    hold on;
    
    for i = 1:nAlg
        [c, ls] = get_compare_style(i, nAlg);
        h = plot(t, results.robotRMSE(i,:), 'LineWidth', 1.3, ...
            'LineStyle', ls, 'Color', c, 'DisplayName', algNames{i});
    end
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Time step', 'FontSize', fs);
    ylabel('Robot position RMSE', 'FontSize', fs);
    xlim([0 50])
    xticks([0 25 50])
    ylim([0.1 10])
    grid on;
    %title('Robot-position RMSE', 'FontSize', fs);

    nexttile;
    hold on;
    legendHandles = gobjects(nAlg,1);
    for i = 1:nAlg
        [c, ls] = get_compare_style(i, nAlg);
        h = plot(t, results.landmarkRMSE(i,:), 'LineWidth', 1.3, ...
            'LineStyle', ls, 'Color', c, 'DisplayName', algNames{i});
        legendHandles(i) = h;
    end
    set(gca, 'YScale', 'log', 'FontSize', fs);
    xlabel('Time step', 'FontSize', fs);
    ylabel('Landmark position RMSE', 'FontSize', fs);
    xlim([0 50])
    xticks([0 25 50])
    ylim([0.5 20])
    grid on;
    %title('Landmark-map RMSE', 'FontSize', fs);

    lgd = legend(legendHandles, algNames, 'Location', 'eastoutside', ...
        'FontSize', fs); %#ok<NASGU>

    if isfield(params, 'saveFigures') && params.saveFigures
        save_figure_local(fig, [params.figurePrefix '_fig1']);
    end
end

function plot_final_trial(results, params)
    vis = results.finalTrialVisualization;
    if isempty(vis)
        return;
    end

    xTrueHist = vis.xTrueHist;
    xHatHist  = vis.xHatHist;
    algNames  = vis.algNames;
    landmarks = vis.landmarks;
    fs = 12;

    idxPlot = [1, 3, 4, 6]; % baseline and improved variants for both families
    labels = algNames(idxPlot);

    fig = create_sized_figure('Final trial trajectories', [100, 100, 600, 320]);
    tiledlayout(1,1,'Padding','compact','TileSpacing','compact');

    for p = 1:1
        a = idxPlot(p);
        nexttile;
        hold on;
        plot(xTrueHist(1,:), xTrueHist(2,:), 'k-', 'LineWidth', 1.8, 'DisplayName', 'Truth path');
        plot(xHatHist(1,:,a), xHatHist(2,:,a), '--', 'LineWidth', 1.4, ...
            'DisplayName', 'Estimated path');

        estLandmarks = reshape(xHatHist(4:end,end,a), 2, []);
        scatter(landmarks(1,:), landmarks(2,:), 30, 'kd','LineWidth', 1, 'DisplayName', 'True landmarks');
        scatter(estLandmarks(1,:), estLandmarks(2,:), 30, 'k', 'x','LineWidth', 1.5, 'DisplayName', 'Estimated landmarks');

        axis equal;
        xlim([-params.worldHalfWidth, params.worldHalfWidth]);
        ylim([-params.worldHalfWidth, params.worldHalfWidth]);
        grid on;
        xlabel('x', 'FontSize', fs);
        ylabel('y', 'FontSize', fs);
        %title(labels{p}, 'FontSize', fs);
        set(gca, 'FontSize', fs);
    end

    lgd = legend('Location', 'eastoutside', 'FontSize', fs); %#ok<NASGU>

    if isfield(params, 'saveFigures') && params.saveFigures
        save_figure_local(fig, [params.figurePrefix '_fig2']);
    end
end

function [c, ls] = get_compare_style(i, nAlg)
% Colours for the six algorithms of the paper are unchanged: the turbo
% index mapping below is evaluated with nCore = 6 regardless of how many
% extra curves are plotted, so the stochastic-EnKF family keeps the blue
% end and the ETKF family keeps the red end.
%
% Any further curves (the extra fixed-inflation reference baselines) are
% drawn in neutral grey with dashed/dotted styles, so that they read as
% references rather than competing with the six algorithms for hue, and
% remain distinguishable in greyscale print.
    nCore = min(nAlg, 6);
    if i <= nCore
        C = turbo(nCore + 6);
        if i <= nCore/2
            idx = i;
        else
            idx = round(nCore*1.5 + 7 - i);
        end
        idx = max(1, min(size(C,1), idx));
        c = C(idx,:);
        ls = '-';
    else
        greys  = [0.45 0.45 0.45; 0.70 0.70 0.70; 0.25 0.25 0.25];
        styles = {'--', ':', '-.'};
        j  = min(i - nCore, size(greys,1));
        c  = greys(j,:);
        ls = styles{min(i - nCore, numel(styles))};
    end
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
