// Thin C ABI for PCL's NormalDistributionsTransform. All optimisation is in PCL.
#include <pcl/registration/ndt.h>
#include <pcl/common/transforms.h>
#include <chrono>
#include <string>
#include <stdexcept>
using Point = pcl::PointXYZ;
using Cloud = pcl::PointCloud<Point>;
using Row4 = Eigen::Matrix<float,4,4,Eigen::RowMajor>;
using Six = Eigen::Matrix<double,6,1>;
using Hess = Eigen::Matrix<double,6,6>;
using Clock = std::chrono::steady_clock;
static thread_local std::string message;
static Cloud::Ptr points(const float *xyz,int count) {
  auto p=pcl::make_shared<Cloud>();
  p->reserve(count);
  for(int i=0;i<count;++i,xyz+=3) p->emplace_back(xyz[0],xyz[1],xyz[2]);
  return p;
}
struct Fit : pcl::NormalDistributionsTransform<Point,Point> {
  bool supported() {return !target_cells_.getCentroids()->empty();}
  double diagnostics(const Eigen::Matrix4f& T,double* curvature) {
    Cloud moved;
    pcl::transformPointCloud(*input_,moved,T);
    Six pose,gradient;
    pose.head<3>()=T.block<3,1>(0,3).cast<double>();
    pose.tail<3>()=Eigen::Affine3f(T).rotation().cast<double>().eulerAngles(0,1,2);
    Hess H;
    double score=computeDerivatives(gradient,H,moved,pose,true);
    Eigen::Map<Hess> dst(curvature);
    dst=H;
    return score/input_->size();
  }
};
extern "C" {
const char* version(){return PCL_VERSION_PRETTY;}
const char* failure(){return message.c_str();}
void release(Fit *f){delete f;}
Fit* prepare(const float* src,int ns,const float* tgt,int nt,double res,double step,double eps){
  try {
    auto f=std::make_unique<Fit>();
    f->setResolution(res);f->setStepSize(step);f->setTransformationEpsilon(eps);
    f->setInputTarget(points(tgt,nt));f->setInputSource(points(src,ns));
    if(!f->supported())throw std::runtime_error("No searchable covariance cells");
    return f.release();
  }catch(const std::exception& e){message=e.what();return nullptr;}
}
int solve(Fit* f,const float* start,int budget,float* final_pose,double* info,double* H){
  try {
    f->setMaximumIterations(budget);
    Cloud aligned;
    const Eigen::Matrix4f guess=Eigen::Map<const Row4>(start);
    auto begin=Clock::now();
    f->align(aligned,guess);
    info[0]=std::chrono::duration<double>(Clock::now()-begin).count();
    Eigen::Map<Row4> result(final_pose);
    result=f->getFinalTransformation();
    if(!result.allFinite())throw std::runtime_error("Nonfinite NDT output");
    info[1]=f->getFinalNumIteration();info[2]=f->hasConverged();
    info[3]=f->diagnostics(result,H);
    return 0;
  }catch(const std::exception& e){message=e.what();return -1;}
}
}
