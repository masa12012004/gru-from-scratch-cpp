#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <array>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <random>

using namespace std;

struct Candle {
    string time;
    double open, high, low, close;
    long   volume;
    int    spread;

    // causal indicators
    double atr14 = 0.0, sma14 = 0.0, slope = 0.0;
    double rsi14 = 0.0, macdHist = 0.0, ret = 0.0, retLag1 = 0.0, retLag2 = 0.0;

    int regime = -1;           // 0..5, or -1 if not computable
    int labelTransition = -1;  // Target 1: regime changes within K bars? 1/0
    int labelVolExp     = -1;  // Target 3: low->high vol within K bars? 1/0/-1(N.A.)

    bool valid = false;

    array<double, 6> feat{};   // normalized features
};

struct Stats { double mean, stddev; };

double median(vector<double> v) {
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double percentileAbs(vector<double> v, double p) {
    for (double& x : v) x = fabs(x);
    sort(v.begin(), v.end());
    return v[(size_t)(v.size() * p)];
}

double zclip(double x, const Stats& s) {
    double z = (x - s.mean) / s.stddev;
    return max(-5.0, min(5.0, z));
}

vector<double> computeEMA(const vector<double>& v, int period) {
    vector<double> e(v.size());
    double k = 2.0 / (period + 1);
    e[0] = v[0];
    for (size_t i = 1; i < v.size(); ++i) e[i] = v[i] * k + e[i - 1] * (1 - k);
    return e;
}

int regimeCode(char vol, char trend) {
    int v = (vol == 'H') ? 1 : 0;
    int t = (trend == 'U') ? 0 : (trend == 'D') ? 1 : 2;
    return v * 3 + t;   // 0..5
}

// ============================ NEURAL NET ============================
const int N_INPUT = 6, N_HIDDEN = 8;

struct NeuralNet {
    vector<vector<double>> W1;
    vector<double> b1, W2;
    double b2 = 0.0;
};

NeuralNet initNet() {
    NeuralNet n;
    n.W1.assign(N_HIDDEN, vector<double>(N_INPUT));
    n.b1.assign(N_HIDDEN, 0.0);
    n.W2.assign(N_HIDDEN, 0.0);
    mt19937 g(42);
    double lim = sqrt(1.0 / N_INPUT);
    uniform_real_distribution<double> d(-lim, lim);
    for (int h = 0; h < N_HIDDEN; ++h) {
        for (int i = 0; i < N_INPUT; ++i) n.W1[h][i] = d(g);
        n.W2[h] = d(g);
    }
    return n;
}

double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }

struct Fwd { array<double, N_HIDDEN> hid; double out; };

Fwd forward(const NeuralNet& n, const array<double, N_INPUT>& x) {
    Fwd r;
    for (int h = 0; h < N_HIDDEN; ++h) {
        double s = n.b1[h];
        for (int i = 0; i < N_INPUT; ++i) s += n.W1[h][i] * x[i];
        r.hid[h] = tanh(s);
    }
    double o = n.b2;
    for (int h = 0; h < N_HIDDEN; ++h) o += n.W2[h] * r.hid[h];
    r.out = sigmoid(o);
    return r;
}

// class-weighted one-epoch update (batch gradient descent)
void trainEpochWeighted(NeuralNet& n, const vector<const Candle*>& tr, int Candle::*lbl,
                        double lr, double lambda, double wPos, double wNeg) {
    vector<vector<double>> gW1(N_HIDDEN, vector<double>(N_INPUT, 0.0));
    vector<double> gb1(N_HIDDEN, 0.0), gW2(N_HIDDEN, 0.0);
    double gb2 = 0.0, wSum = 0.0;

    for (const Candle* c : tr) {
        int y = c->*lbl;
        double w = (y == 1) ? wPos : wNeg;
        Fwd f = forward(n, c->feat);
        double err = (f.out - y) * w;

        for (int h = 0; h < N_HIDDEN; ++h) gW2[h] += err * f.hid[h];
        gb2 += err;
        for (int h = 0; h < N_HIDDEN; ++h) {
            double dh = err * n.W2[h] * (1 - f.hid[h] * f.hid[h]);
            for (int i = 0; i < N_INPUT; ++i) gW1[h][i] += dh * c->feat[i];
            gb1[h] += dh;
        }
        wSum += w;
    }

    for (int h = 0; h < N_HIDDEN; ++h) {
        for (int i = 0; i < N_INPUT; ++i)
            n.W1[h][i] -= lr * (gW1[h][i] / wSum + lambda * n.W1[h][i]);
        n.b1[h] -= lr * (gb1[h] / wSum);
        n.W2[h] -= lr * (gW2[h] / wSum + lambda * n.W2[h]);
    }
    n.b2 -= lr * (gb2 / wSum);
}

struct Metrics {
    int tp = 0, tn = 0, fp = 0, fn = 0;
    double accuracy()  const { int t = tp + tn + fp + fn; return t ? 100.0 * (tp + tn) / t : 0; }
    double precision() const { return (tp + fp) ? 100.0 * tp / (tp + fp) : 0; }
    double recall()    const { return (tp + fn) ? 100.0 * tp / (tp + fn) : 0; }
};

Metrics evaluate(const NeuralNet& n, const vector<const Candle*>& data, int Candle::*lbl, double thr) {
    Metrics m;
    for (const Candle* c : data) {
        int pred = forward(n, c->feat).out >= thr ? 1 : 0;
        int y = c->*lbl;
        if (pred == 1 && y == 1) m.tp++;
        else if (pred == 0 && y == 0) m.tn++;
        else if (pred == 1 && y == 0) m.fp++;
        else m.fn++;
    }
    return m;
}

void sweepThresholds(const NeuralNet& n, const vector<const Candle*>& data, int Candle::*lbl) {
    cout << "  thresh   prec%    recall%   F1\n";
    for (double t = 0.10; t <= 0.901; t += 0.10) {
        int tp = 0, fp = 0, fn = 0;
        for (const Candle* c : data) {
            int pred = forward(n, c->feat).out >= t ? 1 : 0;
            int y = c->*lbl;
            if (pred == 1 && y == 1) tp++;
            else if (pred == 1 && y == 0) fp++;
            else if (pred == 0 && y == 1) fn++;
        }
        double prec = (tp + fp) ? 100.0 * tp / (tp + fp) : 0;
        double rec  = (tp + fn) ? 100.0 * tp / (tp + fn) : 0;
        double f1   = (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;
        cout << "   " << fixed << setprecision(2) << t
             << "    " << setw(6) << prec
             << "   " << setw(6) << rec
             << "   " << setw(6) << f1 << "\n";
    }
}

// compute class weights from a training pointer list for a given label
void classWeights(const vector<const Candle*>& tr, int Candle::*lbl, double& wPos, double& wNeg) {
    long pos = 0, tot = 0;
    for (const Candle* c : tr) { pos += (c->*lbl); ++tot; }
    long neg = tot - pos;
    wPos = (pos > 0) ? (double)tot / (2.0 * pos) : 1.0;
    wNeg = (neg > 0) ? (double)tot / (2.0 * neg) : 1.0;
}
// ====================================================================

int main() {
    ifstream file("data/EURUSD_M15.csv");
    if (!file.is_open()) { cerr << "Cannot open input.\n"; return 1; }

    vector<Candle> C;
    string line;
    getline(file, line);   // header
    while (getline(file, line)) {
        stringstream ss(line);
        Candle c; string f;
        getline(ss, f, ','); c.time   = f;
        getline(ss, f, ','); c.open   = stod(f);
        getline(ss, f, ','); c.high   = stod(f);
        getline(ss, f, ','); c.low    = stod(f);
        getline(ss, f, ','); c.close  = stod(f);
        getline(ss, f, ','); c.volume = stol(f);
        getline(ss, f, ','); c.spread = stoi(f);
        C.push_back(c);
    }
    file.close();
    size_t n = C.size();
    cout << "Loaded " << n << " candles.\n";

    // ---- causal indicators ----
    vector<double> tr(n);
    tr[0] = C[0].high - C[0].low;
    for (size_t i = 1; i < n; ++i)
        tr[i] = max({C[i].high - C[i].low,
                     fabs(C[i].high - C[i-1].close),
                     fabs(C[i].low  - C[i-1].close)});

    const int ATR_P = 14, SMA_P = 14, SLOPE_LAG = 8, RSI_P = 14;
    for (size_t i = 0; i < n; ++i) {
        if (i + 1 >= (size_t)ATR_P) { double s=0; for (size_t j=i+1-ATR_P;j<=i;++j) s+=tr[j]; C[i].atr14 = s/ATR_P; }
        if (i + 1 >= (size_t)SMA_P) { double s=0; for (size_t j=i+1-SMA_P;j<=i;++j) s+=C[j].close; C[i].sma14 = s/SMA_P; }
        C[i].ret = (i == 0) ? 0.0 : (C[i].close - C[i-1].close) / C[i-1].close * 100.0;
    }
    for (size_t i = 0; i < n; ++i)
        if (i >= (size_t)SLOPE_LAG && C[i].sma14 && C[i-SLOPE_LAG].sma14)
            C[i].slope = (C[i].sma14 - C[i-SLOPE_LAG].sma14) / C[i-SLOPE_LAG].sma14 * 100.0;
    for (size_t i = (size_t)RSI_P; i < n; ++i) {
        double g=0, l=0;
        for (size_t j=i-RSI_P+1;j<=i;++j) { double ch=C[j].close-C[j-1].close; if(ch>0)g+=ch; else l+=-ch; }
        double ag=g/RSI_P, al=l/RSI_P;
        C[i].rsi14 = (al==0)?100.0:100.0-100.0/(1.0+ag/al);
    }
    {
        vector<double> cl(n);
        for (size_t i=0;i<n;++i) cl[i]=C[i].close;
        auto e12=computeEMA(cl,12), e26=computeEMA(cl,26);
        vector<double> mac(n);
        for (size_t i=0;i<n;++i) mac[i]=e12[i]-e26[i];
        auto sig=computeEMA(mac,9);
        for (size_t i=0;i<n;++i) C[i].macdHist=mac[i]-sig[i];
    }
    for (size_t i=0;i<n;++i) { if(i>=1)C[i].retLag1=C[i-1].ret; if(i>=2)C[i].retLag2=C[i-2].ret; }

    // ---- thresholds from TRAIN portion only ----
    const size_t WARMUP = 40;
    vector<size_t> validIdx;
    for (size_t i=WARMUP;i<n;++i) validIdx.push_back(i);
    size_t split = (size_t)(validIdx.size()*0.8);

    vector<double> atrTrain, slopeTrain;
    for (size_t k=0;k<split;++k) { atrTrain.push_back(C[validIdx[k]].atr14); slopeTrain.push_back(C[validIdx[k]].slope); }
    double atrMed   = median(atrTrain);
    double slopeBand = percentileAbs(slopeTrain, 0.33);
    cout << "ATR median (train): " << fixed << setprecision(6) << atrMed
         << "   slope band: " << slopeBand << "\n";

    // ---- assign regimes ----
    for (size_t i=WARMUP;i<n;++i) {
        char vol   = (C[i].atr14 > atrMed) ? 'H' : 'L';
        char trend = (fabs(C[i].slope) < slopeBand) ? 'F' : (C[i].slope > 0 ? 'U' : 'D');
        C[i].regime = regimeCode(vol, trend);
    }

    // ---- targets, K=8 ----
    const int K = 8;
    for (size_t i=WARMUP;i<n;++i) {
        if (C[i].regime < 0) continue;
        int lab1=0; bool ok=true;
        for (int k=1;k<=K;++k){ size_t j=i+k; if(j>=n||C[j].regime<0){ok=false;break;} if(C[j].regime!=C[i].regime){lab1=1;break;} }
        if (ok) C[i].labelTransition = lab1;
        if (C[i].regime <= 2) {   // currently low-vol
            int lab3=0; bool ok3=true;
            for (int k=1;k<=K;++k){ size_t j=i+k; if(j>=n||C[j].regime<0){ok3=false;break;} if(C[j].regime>=3){lab3=1;break;} }
            if (ok3) C[i].labelVolExp = lab3;
        }
        C[i].valid = (C[i].labelTransition != -1);
    }

    // ---- collect valid candles chronologically ----
    vector<Candle*> allValid;
    for (size_t i=WARMUP;i<n;++i) if (C[i].valid) allValid.push_back(&C[i]);
    size_t vsplit = (size_t)(allValid.size()*0.8);

    // ---- feature stats from TRAIN only ----
    auto statOf = [&](double Candle::*f) {
        double s=0; for (size_t k=0;k<vsplit;++k) s += (*allValid[k]).*f;
        double m=s/vsplit, sq=0;
        for (size_t k=0;k<vsplit;++k){ double x=(*allValid[k]).*f - m; sq+=x*x; }
        return Stats{m, sqrt(sq/vsplit)};
    };
    Stats sSlope=statOf(&Candle::slope), sRsi=statOf(&Candle::rsi14),
          sMacd=statOf(&Candle::macdHist), sAtr=statOf(&Candle::atr14),
          sL1=statOf(&Candle::retLag1), sL2=statOf(&Candle::retLag2);

    for (Candle* c : allValid)
        c->feat = { zclip(c->slope,sSlope), zclip(c->rsi14,sRsi), zclip(c->macdHist,sMacd),
                    zclip(c->atr14,sAtr), zclip(c->retLag1,sL1), zclip(c->retLag2,sL2) };

    vector<const Candle*> train1(allValid.begin(), allValid.begin()+vsplit);
    vector<const Candle*> test1 (allValid.begin()+vsplit, allValid.end());

    // ============ TARGET 1: transition prediction (weighted) ============
    cout << "\n===== TARGET 1: regime transition within " << K << " bars =====\n";
    cout << "Train: " << train1.size() << "  Test: " << test1.size() << "\n";
    {
        double wPos, wNeg;
        classWeights(train1, &Candle::labelTransition, wPos, wNeg);
        cout << fixed << setprecision(3) << "class weights  wPos=" << wPos << " wNeg=" << wNeg << "\n";

        NeuralNet net = initNet();
        for (int e=0;e<400;++e) trainEpochWeighted(net, train1, &Candle::labelTransition, 0.05, 0.001, wPos, wNeg);

        Metrics m = evaluate(net, test1, &Candle::labelTransition, 0.5);
        int pos=0; for (auto c:test1) pos+=c->labelTransition;
        double base = 100.0 * max((int)test1.size()-pos, pos) / test1.size();
        cout << setprecision(2) << "@0.5  acc=" << m.accuracy() << "%  (baseline " << base
             << "%)  prec=" << m.precision() << "%  recall=" << m.recall() << "%\n";
        sweepThresholds(net, test1, &Candle::labelTransition);
    }

    // ============ TARGET 3: vol expansion (weighted, low-vol only) ============
    vector<const Candle*> train3, test3;
    for (size_t k=0;k<vsplit;++k)               if (allValid[k]->labelVolExp!=-1) train3.push_back(allValid[k]);
    for (size_t k=vsplit;k<allValid.size();++k) if (allValid[k]->labelVolExp!=-1) test3.push_back(allValid[k]);

    cout << "\n===== TARGET 3: low->high vol expansion within " << K << " bars =====\n";
    cout << "Train: " << train3.size() << "  Test: " << test3.size() << "\n";
    {
        double wPos, wNeg;
        classWeights(train3, &Candle::labelVolExp, wPos, wNeg);
        cout << fixed << setprecision(3) << "class weights  wPos=" << wPos << " wNeg=" << wNeg << "\n";

        NeuralNet net = initNet();
        for (int e=0;e<400;++e) trainEpochWeighted(net, train3, &Candle::labelVolExp, 0.05, 0.001, wPos, wNeg);

        Metrics m = evaluate(net, test3, &Candle::labelVolExp, 0.5);
        int pos=0; for (auto c:test3) pos+=c->labelVolExp;
        double base = 100.0 * (test3.size()-pos) / test3.size();
        cout << setprecision(2) << "@0.5  acc=" << m.accuracy() << "%  (always-0 baseline " << base
             << "%)  prec=" << m.precision() << "%  recall=" << m.recall() << "%\n";
        cout << "positive base rate in test: " << 100.0*pos/test3.size() << "%\n";
        sweepThresholds(net, test3, &Candle::labelVolExp);
    }

    return 0;
}