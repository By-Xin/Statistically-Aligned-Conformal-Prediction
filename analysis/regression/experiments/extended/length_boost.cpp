#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

using Vector = std::vector<double>;
using Index = std::vector<int>;

struct Block {
    double value, weight;
    int count;
};

extern "C" double soft_quantile(int size, const double* score, const double* weights, double* gradient) {
    Index order(size);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(),order.end(),[&](int left,int right){return score[left]<score[right];});
    std::vector<Block> blocks;
    blocks.reserve(size);
    for (int pos=0;pos<size;++pos) {
        Block next{score[order[pos]]-pos,weights[pos],1};
        while (!blocks.empty() && blocks.back().value<=next.value) {
            auto prev=blocks.back();
            blocks.pop_back();
            next.value=(prev.value*prev.count+next.value*next.count)/(prev.count+next.count);
            next.count+=prev.count;
            next.weight+=prev.weight;
        }
        blocks.push_back(next);
    }
    double quantile=0;
    int pos=0;
    for (auto block:blocks) {
        for(int offset=0;offset<block.count;++offset,++pos) {
            gradient[order[pos]]=block.weight/block.count;
            quantile+=weights[pos]*(pos+block.value);
        }
    }
    return quantile;
}

extern "C" void boost(int fit,int total,int width,int rounds,int validation,const double* features,
                     const double* residual,const double* weights,double* location,double* scale,double* losses) {
    std::vector<Index> orders(width,Index(fit));
    auto feature=[&](int row,int col){return features[row*width+col];};
    for(int col=0;col<width;++col) {
        auto& order=orders[col];
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int left,int right){return feature(left,col)<feature(right,col);});
    }
    Vector score(fit),gradient(fit),heldout(validation);
    for(int round=0;round<=rounds;++round) {
        if (validation>0) {
            double sum=0;
            for(int row=fit;row<total;++row) {
                sum+=scale[row];
                heldout[row-fit]=std::abs(residual[row]-location[row])/scale[row];
            }
            int rank=(9*(validation+1)+9)/10-1;
            std::nth_element(heldout.begin(),heldout.begin()+rank,heldout.end());
            losses[round]=2*sum/validation*heldout[rank];
        }
        if(round==rounds) break;
        for(int coordinate=0;coordinate<2;++coordinate) {
            double mean=std::accumulate(scale,scale+fit,0.)/fit;
            for(int row=0;row<fit;++row) score[row]=std::abs(residual[row]-location[row])/scale[row];
            double quantile=soft_quantile(fit,score.data(),weights,gradient.data());
            for(int row=0;row<fit;++row) {
                double delta=residual[row]-location[row];
                double multiplier=2*mean*gradient[row]/scale[row];
                gradient[row]=coordinate==0 ? 2*quantile/fit-multiplier*score[row] : -multiplier*((delta>0)-(delta<0));
            }
            double sum=std::accumulate(gradient.begin(),gradient.end(),0.);
            double best=sum*sum/(fit+1),left_leaf=-sum/(fit+1),right_leaf=left_leaf,cut=0;
            int variable=0;
            for(int col=0;col<width;++col) {
                const auto& order=orders[col];
                double prefix=0;
                for(int count=1;count<fit;++count) {
                    prefix+=gradient[order[count-1]];
                    double lower=feature(order[count-1],col), upper=feature(order[count],col);
                    if(lower==upper) continue;
                    double gain=prefix*prefix/(count+1)+(sum-prefix)*(sum-prefix)/(fit-count+1);
                    if(gain>best) {
                        best=gain;
                        variable=col;
                        cut=(lower+upper)/2;
                        left_leaf=-prefix/(count+1);
                        right_leaf=-(sum-prefix)/(fit-count+1);
                    }
                }
            }
            for(int row=0;row<total;++row) {
                double change=feature(row,variable)<cut ? left_leaf:right_leaf;
                if(coordinate==0) scale[row]=std::max(.01,scale[row]+change);
                else location[row]+=change;
            }
        }
    }
}
