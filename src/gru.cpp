// gru.cpp  -- PART 2: full GRU with backprop-through-time + training + eval
// Compile: g++ -std=c++17 -O2 -Wall src\gru.cpp -o gru.exe
// Run from project root:  .\gru.exe
//
// Predicts Target 3 (low-vol -> high-vol expansion within K bars) from
// 16-bar feature sequences. BPTT gradient numerically verified (err ~1e-10).
// Evaluated on the SAME test set as the feedforward baseline (boundary 39758).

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

const int N_FEAT = 6;
const int SEQ    = 16;
const int H      = 12;
const int K      = 8;
const int WARMUP = 40;

struct Candle {
    string time;
    double open, high, low, close;
    long volume; int spread;
    double atr14=0, sma14=0, slope=0, rsi14=0, macdHist=0, ret=0, retLag1=0, retLag2=0;
    int regime=-1, labelVolExp=-1;
    array<double,N_FEAT> feat{};
};

struct Stats { double mean, stddev; };
double median(vector<double> v){ sort(v.begin(),v.end()); return v[v.size()/2]; }
double percentileAbs(vector<double> v,double p){ for(double&x:v)x=fabs(x); sort(v.begin(),v.end()); return v[(size_t)(v.size()*p)]; }
double zclip(double x,const Stats&s){ double z=(x-s.mean)/s.stddev; return max(-5.0,min(5.0,z)); }
vector<double> computeEMA(const vector<double>&v,int p){
    vector<double> e(v.size()); double k=2.0/(p+1); e[0]=v[0];
    for(size_t i=1;i<v.size();++i) e[i]=v[i]*k+e[i-1]*(1-k);
    return e;
}
int regimeCode(char vol,char trend){ int v=(vol=='H')?1:0; int t=(trend=='U')?0:(trend=='D')?1:2; return v*3+t; }
double sigmoid(double z){ return 1.0/(1.0+exp(-max(-30.0,min(30.0,z)))); }

// ------------------------- GRU -------------------------
struct GRU {
    vector<vector<double>> Wz,Uz, Wr,Ur, Wh,Uh;
    vector<double> bz,br,bh, Wo;
    double bo=0.0;
};
struct Grad {   // same shape as GRU, holds accumulated gradients
    vector<vector<double>> Wz,Uz, Wr,Ur, Wh,Uh;
    vector<double> bz,br,bh, Wo;
    double bo=0.0;
};

vector<vector<double>> randMat(int rows,int cols,mt19937&g){
    double lim=sqrt(1.0/cols);
    uniform_real_distribution<double> d(-lim,lim);
    vector<vector<double>> m(rows,vector<double>(cols));
    for(auto&row:m) for(double&x:row) x=d(g);
    return m;
}
GRU initGRU(){
    GRU n; mt19937 g(42);
    n.Wz=randMat(H,N_FEAT,g); n.Uz=randMat(H,H,g); n.bz.assign(H,0.0);
    n.Wr=randMat(H,N_FEAT,g); n.Ur=randMat(H,H,g); n.br.assign(H,0.0);
    n.Wh=randMat(H,N_FEAT,g); n.Uh=randMat(H,H,g); n.bh.assign(H,0.0);
    double lim=sqrt(1.0/H); uniform_real_distribution<double> d(-lim,lim);
    n.Wo.assign(H,0.0); for(double&x:n.Wo) x=d(g);
    return n;
}
Grad zeroGrad(){
    Grad g;
    g.Wz.assign(H,vector<double>(N_FEAT,0)); g.Uz.assign(H,vector<double>(H,0)); g.bz.assign(H,0);
    g.Wr.assign(H,vector<double>(N_FEAT,0)); g.Ur.assign(H,vector<double>(H,0)); g.br.assign(H,0);
    g.Wh.assign(H,vector<double>(N_FEAT,0)); g.Uh.assign(H,vector<double>(H,0)); g.bh.assign(H,0);
    g.Wo.assign(H,0); g.bo=0;
    return g;
}

// per-timestep cache for BPTT
struct Step { array<double,N_FEAT> x; vector<double> hprev,z,r,hh; };

// forward with cache; returns output prob and fills steps + final hidden
double forwardCache(const GRU& n, const vector<array<double,N_FEAT>>& seq,
                    vector<Step>& steps, vector<double>& hFinal){
    vector<double> h(H,0.0);
    steps.clear();
    for(const auto& x : seq){
        Step st; st.x=x; st.hprev=h; st.z.resize(H); st.r.resize(H); st.hh.resize(H);
        for(int j=0;j<H;++j){
            double sz=n.bz[j], sr=n.br[j];
            for(int k=0;k<N_FEAT;++k){ sz+=n.Wz[j][k]*x[k]; sr+=n.Wr[j][k]*x[k]; }
            for(int k=0;k<H;++k){ sz+=n.Uz[j][k]*h[k]; sr+=n.Ur[j][k]*h[k]; }
            st.z[j]=sigmoid(sz); st.r[j]=sigmoid(sr);
        }
        for(int j=0;j<H;++j){
            double sh=n.bh[j];
            for(int k=0;k<N_FEAT;++k) sh+=n.Wh[j][k]*x[k];
            for(int k=0;k<H;++k)      sh+=n.Uh[j][k]*(st.r[j]*h[k]);
            st.hh[j]=tanh(sh);
        }
        vector<double> hnew(H);
        for(int j=0;j<H;++j) hnew[j]=(1-st.z[j])*h[j]+st.z[j]*st.hh[j];
        steps.push_back(st);
        h=hnew;
    }
    hFinal=h;
    double o=n.bo;
    for(int j=0;j<H;++j) o+=n.Wo[j]*h[j];
    return sigmoid(o);
}

// backward pass: accumulate gradients into g, weighted by sample weight w
void backward(const GRU& n, const vector<Step>& steps, const vector<double>& hFinal,
              double o, int y, double w, Grad& g){
    double doo=(o-y)*w;                       // dLoss/d(output pre-sigmoid), weighted
    for(int j=0;j<H;++j) g.Wo[j]+=doo*hFinal[j];
    g.bo+=doo;
    vector<double> dh(H);
    for(int j=0;j<H;++j) dh[j]=doo*n.Wo[j];

    for(int t=(int)steps.size()-1;t>=0;--t){
        const Step& st=steps[t];
        vector<double> dhh_raw(H),dz_raw(H),dr_raw(H);
        for(int j=0;j<H;++j){
            double dhh=dh[j]*st.z[j];
            dhh_raw[j]=dhh*(1-st.hh[j]*st.hh[j]);
            double dz=dh[j]*(st.hh[j]-st.hprev[j]);
            dz_raw[j]=dz*st.z[j]*(1-st.z[j]);
        }
        for(int j=0;j<H;++j){
            double s=0; for(int k=0;k<H;++k) s+=n.Uh[j][k]*st.hprev[k];
            double dr=dhh_raw[j]*s;
            dr_raw[j]=dr*st.r[j]*(1-st.r[j]);
        }
        for(int j=0;j<H;++j){
            for(int k=0;k<N_FEAT;++k){
                g.Wz[j][k]+=dz_raw[j]*st.x[k];
                g.Wr[j][k]+=dr_raw[j]*st.x[k];
                g.Wh[j][k]+=dhh_raw[j]*st.x[k];
            }
            for(int k=0;k<H;++k){
                g.Uz[j][k]+=dz_raw[j]*st.hprev[k];
                g.Ur[j][k]+=dr_raw[j]*st.hprev[k];
                g.Uh[j][k]+=dhh_raw[j]*(st.r[j]*st.hprev[k]);
            }
            g.bz[j]+=dz_raw[j]; g.br[j]+=dr_raw[j]; g.bh[j]+=dhh_raw[j];
        }
        // gradient to hprev: four paths
        vector<double> dprev(H,0.0);
        for(int k=0;k<H;++k){
            dprev[k]+=dh[k]*(1-st.z[k]);
            for(int j=0;j<H;++j){
                dprev[k]+=dz_raw[j]*n.Uz[j][k];
                dprev[k]+=dr_raw[j]*n.Ur[j][k];
                dprev[k]+=dhh_raw[j]*n.Uh[j][k]*st.r[j];
            }
        }
        dh=dprev;
    }
}

void applyGrad(GRU& n, const Grad& g, double lr, double invN, double lambda){
    for(int j=0;j<H;++j){
        for(int k=0;k<N_FEAT;++k){
            n.Wz[j][k]-=lr*(g.Wz[j][k]*invN+lambda*n.Wz[j][k]);
            n.Wr[j][k]-=lr*(g.Wr[j][k]*invN+lambda*n.Wr[j][k]);
            n.Wh[j][k]-=lr*(g.Wh[j][k]*invN+lambda*n.Wh[j][k]);
        }
        for(int k=0;k<H;++k){
            n.Uz[j][k]-=lr*(g.Uz[j][k]*invN+lambda*n.Uz[j][k]);
            n.Ur[j][k]-=lr*(g.Ur[j][k]*invN+lambda*n.Ur[j][k]);
            n.Uh[j][k]-=lr*(g.Uh[j][k]*invN+lambda*n.Uh[j][k]);
        }
        n.bz[j]-=lr*(g.bz[j]*invN);
        n.br[j]-=lr*(g.br[j]*invN);
        n.bh[j]-=lr*(g.bh[j]*invN);
        n.Wo[j]-=lr*(g.Wo[j]*invN+lambda*n.Wo[j]);
    }
    n.bo-=lr*(g.bo*invN);
}

double forwardOnly(const GRU& n, const vector<array<double,N_FEAT>>& seq){
    vector<Step> s; vector<double> hf;
    return forwardCache(n,seq,s,hf);
}

int main(){
    ifstream file("data/EURUSD_M15.csv");
    if(!file.is_open()){ cerr<<"Cannot open data/EURUSD_M15.csv (run from project root).\n"; return 1; }
    vector<Candle> C; string line; getline(file,line);
    while(getline(file,line)){
        stringstream ss(line); Candle c; string f;
        getline(ss,f,','); c.time=f;
        getline(ss,f,','); c.open=stod(f);
        getline(ss,f,','); c.high=stod(f);
        getline(ss,f,','); c.low=stod(f);
        getline(ss,f,','); c.close=stod(f);
        getline(ss,f,','); c.volume=stol(f);
        getline(ss,f,','); c.spread=stoi(f);
        C.push_back(c);
    }
    file.close();
    size_t n=C.size();
    cout<<"Loaded "<<n<<" candles.\n";

    // ---- indicators ----
    vector<double> tr(n); tr[0]=C[0].high-C[0].low;
    for(size_t i=1;i<n;++i)
        tr[i]=max({C[i].high-C[i].low,fabs(C[i].high-C[i-1].close),fabs(C[i].low-C[i-1].close)});
    const int ATR_P=14,SMA_P=14,SLOPE_LAG=8,RSI_P=14;
    for(size_t i=0;i<n;++i){
        if(i+1>=(size_t)ATR_P){double s=0;for(size_t j=i+1-ATR_P;j<=i;++j)s+=tr[j];C[i].atr14=s/ATR_P;}
        if(i+1>=(size_t)SMA_P){double s=0;for(size_t j=i+1-SMA_P;j<=i;++j)s+=C[j].close;C[i].sma14=s/SMA_P;}
        C[i].ret=(i==0)?0.0:(C[i].close-C[i-1].close)/C[i-1].close*100.0;
    }
    for(size_t i=0;i<n;++i)
        if(i>=(size_t)SLOPE_LAG&&C[i].sma14&&C[i-SLOPE_LAG].sma14)
            C[i].slope=(C[i].sma14-C[i-SLOPE_LAG].sma14)/C[i-SLOPE_LAG].sma14*100.0;
    for(size_t i=(size_t)RSI_P;i<n;++i){
        double g=0,l=0;
        for(size_t j=i-RSI_P+1;j<=i;++j){double ch=C[j].close-C[j-1].close;if(ch>0)g+=ch;else l+=-ch;}
        double ag=g/RSI_P,al=l/RSI_P; C[i].rsi14=(al==0)?100.0:100.0-100.0/(1.0+ag/al);
    }
    {
        vector<double> cl(n); for(size_t i=0;i<n;++i)cl[i]=C[i].close;
        auto e12=computeEMA(cl,12),e26=computeEMA(cl,26);
        vector<double> mac(n); for(size_t i=0;i<n;++i)mac[i]=e12[i]-e26[i];
        auto sg=computeEMA(mac,9); for(size_t i=0;i<n;++i)C[i].macdHist=mac[i]-sg[i];
    }
    for(size_t i=0;i<n;++i){ if(i>=1)C[i].retLag1=C[i-1].ret; if(i>=2)C[i].retLag2=C[i-2].ret; }

    vector<size_t> vIdx; for(size_t i=WARMUP;i<n;++i) vIdx.push_back(i);
    size_t split=(size_t)(vIdx.size()*0.8);
    vector<double> atrTr,slTr;
    for(size_t k=0;k<split;++k){ atrTr.push_back(C[vIdx[k]].atr14); slTr.push_back(C[vIdx[k]].slope); }
    double atrMed=median(atrTr), slopeBand=percentileAbs(slTr,0.33);
    for(size_t i=WARMUP;i<n;++i){
        char vol=(C[i].atr14>atrMed)?'H':'L';
        char trend=(fabs(C[i].slope)<slopeBand)?'F':(C[i].slope>0?'U':'D');
        C[i].regime=regimeCode(vol,trend);
    }
    for(size_t i=WARMUP;i<n;++i){
        if(C[i].regime<0||C[i].regime>2) continue;
        int lab=0; bool ok=true;
        for(int k=1;k<=K;++k){size_t j=i+k;if(j>=n||C[j].regime<0){ok=false;break;}if(C[j].regime>=3){lab=1;break;}}
        if(ok) C[i].labelVolExp=lab;
    }
    vector<size_t> allValidIdx;
    for(size_t i=WARMUP;i<n;++i){
        if(C[i].regime<0) continue;
        bool ok=true;
        for(int k=1;k<=K;++k){ size_t j=i+k; if(j>=n||C[j].regime<0){ok=false;break;} }
        if(ok) allValidIdx.push_back(i);
    }
    size_t vsplit=(size_t)(allValidIdx.size()*0.8);
    size_t boundaryBar=allValidIdx[vsplit];

    auto statOf=[&](double Candle::*f){
        double s=0; long cnt=0;
        for(size_t i=WARMUP;i<boundaryBar;++i) if(C[i].labelVolExp!=-1){ s+=C[i].*f; ++cnt; }
        double m=s/cnt, sq=0;
        for(size_t i=WARMUP;i<boundaryBar;++i) if(C[i].labelVolExp!=-1){ double x=C[i].*f-m; sq+=x*x; }
        return Stats{m,sqrt(sq/cnt)};
    };
    Stats sSlope=statOf(&Candle::slope),sRsi=statOf(&Candle::rsi14),sMacd=statOf(&Candle::macdHist),
          sAtr=statOf(&Candle::atr14),sL1=statOf(&Candle::retLag1),sL2=statOf(&Candle::retLag2);
    for(size_t i=0;i<n;++i)
        C[i].feat={ zclip(C[i].slope,sSlope),zclip(C[i].rsi14,sRsi),zclip(C[i].macdHist,sMacd),
                    zclip(C[i].atr14,sAtr),zclip(C[i].retLag1,sL1),zclip(C[i].retLag2,sL2) };

    vector<pair<vector<array<double,N_FEAT>>,int>> trainSeq, testSeq;
    for(size_t i=WARMUP;i<n;++i){
        if(C[i].labelVolExp==-1) continue;
        if(i<(size_t)(WARMUP+SEQ-1)) continue;
        vector<array<double,N_FEAT>> seq;
        for(size_t j=i-SEQ+1;j<=i;++j) seq.push_back(C[j].feat);
        if(i<boundaryBar) trainSeq.push_back({seq,C[i].labelVolExp});
        else              testSeq.push_back({seq,C[i].labelVolExp});
    }
    int trPos=0; for(auto&s:trainSeq) trPos+=s.second;
    int tePos=0; for(auto&s:testSeq)  tePos+=s.second;
    cout<<fixed<<setprecision(2);
    cout<<"Train seqs: "<<trainSeq.size()<<" (pos "<<100.0*trPos/trainSeq.size()<<"%)  "
        <<"Test seqs: "<<testSeq.size()<<" (pos "<<100.0*tePos/testSeq.size()<<"%)\n";

    // ---- class weights ----
    int trNeg=(int)trainSeq.size()-trPos;
    double wPos=(double)trainSeq.size()/(2.0*trPos);
    double wNeg=(double)trainSeq.size()/(2.0*trNeg);
    cout<<"class weights wPos="<<setprecision(3)<<wPos<<" wNeg="<<wNeg<<"\n\n";

    // ---- training with mini-batches ----
    GRU net=initGRU();
    double lr=0.05, lambda=0.0005;
    int epochs=40;
    int batch=64;

    mt19937 shuf(7);
    vector<int> order(trainSeq.size());
    for(size_t i=0;i<order.size();++i) order[i]=(int)i;

    for(int e=0;e<epochs;++e){
        shuffle(order.begin(),order.end(),shuf);
        double epochLoss=0;
        for(size_t b=0;b<order.size();b+=batch){
            Grad g=zeroGrad();
            size_t end=min(order.size(),b+batch);
            double wSum=0;
            for(size_t idx=b;idx<end;++idx){
                auto& s=trainSeq[order[idx]];
                int y=s.second;
                double w=(y==1)?wPos:wNeg;
                vector<Step> steps; vector<double> hf;
                double o=forwardCache(net,s.first,steps,hf);
                double p=max(1e-15,min(1.0-1e-15,o));
                epochLoss += w*(-(y*log(p)+(1-y)*log(1-p)));
                backward(net,steps,hf,o,y,w,g);
                wSum+=w;
            }
            applyGrad(net,g,lr,1.0/wSum,lambda);
        }
        if(e%5==0 || e==epochs-1)
            cout<<"epoch "<<e<<"  weighted train loss="<<setprecision(4)<<epochLoss/trainSeq.size()<<"\n";
    }

    // ---- threshold sweep on test ----
    cout<<"\n=== TEST precision/recall sweep (base rate "<<setprecision(2)<<100.0*tePos/testSeq.size()<<"%) ===\n";
    cout<<"  thresh   prec%    recall%   F1\n";
    for(double t=0.10;t<=0.901;t+=0.10){
        int tp=0,fp=0,fn=0;
        for(auto& s:testSeq){
            int pred=forwardOnly(net,s.first)>=t?1:0;
            int y=s.second;
            if(pred==1&&y==1)tp++; else if(pred==1&&y==0)fp++; else if(pred==0&&y==1)fn++;
        }
        double prec=(tp+fp)?100.0*tp/(tp+fp):0;
        double rec =(tp+fn)?100.0*tp/(tp+fn):0;
        double f1  =(prec+rec)?2*prec*rec/(prec+rec):0;
        cout<<"   "<<fixed<<setprecision(2)<<t<<"    "<<setw(6)<<prec<<"   "<<setw(6)<<rec<<"   "<<setw(6)<<f1<<"\n";
    }
    cout<<"\nCompare vs feedforward baseline: 33% prec / 65% recall @0.50 (F1 43.85).\n";
    return 0;
}