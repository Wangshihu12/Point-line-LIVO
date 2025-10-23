/****************************************************************************
 *
 * Copyright (c) 2024 shitong_2001@163.com. All Rights Reserved
 *
 ***************************************************************************/
/**
 * @file livo.cc
 **/

#include "livo.h"

#include <fstream>
#include <iomanip>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <glog/logging.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/point_cloud_conversion.h>
#include <omp.h>

#include "common/mtk/lie_algebra.h"
#include "common/mtk/so3.h"
#include "log.h"

namespace livo {

int32_t log_pos_index = 0;

double t_imu_pre = 0.;
double t_lid_pre = 0.;
double t_vis_pre = 0.;
double t_lid_obs = 0.;
double t_vis_obs = 0.;
double t_ieskf = 0.;
double t_map_inc = 0.;
double t_total = 0.;

namespace {
constexpr double kMathEpsilon = 1.0e-8;
}  // namespace

void LIVO::SyncPackage::clear() {
  imu_msgs.clear();
  points_msg = nullptr;
  img_msg = nullptr;
}

LIVO::LIVO(const YAML::Node& config, ros::NodeHandle& nh) {
  std::string lidar_topic = config["common"]["lid_topic"].as<std::string>();
  std::string imu_topic = config["common"]["imu_topic"].as<std::string>();
  std::string img_topic = config["common"]["img_topic"].as<std::string>();
  imu_time_offset_ = config["common"]["imu_time_offset"].as<double>(0.);
  img_time_offset_ = config["common"]["img_time_offset"].as<double>(0.);
  map_init_times_ = config["hybrid_map"]["init_iter_times"].as<int32_t>(5);

  map_.reset(new HybridMap(config["hybrid_map"]));
  imu_handler_.reset(new ImuHandler(config["imu_handler"]));
  lidar_handler_.reset(new LidarHandler(config["lidar_handler"], nh, map_));
  if (!img_topic.empty()) {
    cam_handler_.reset(new CamHandler(config["cam_handler"], nh, map_));
  }

  sync_package_.clear();
  x_.rot = mtk::SO3(Eigen::Quaternionf::Identity());
  x_.pos = Eigen::Vector3f::Zero();
  x_.vel = Eigen::Vector3f::Zero();
  x_.bg = Eigen::Vector3f::Zero();
  x_.ba = Eigen::Vector3f::Zero();
  x_.offset_ril = mtk::SO3(lidar_handler_->ril());
  x_.offset_til = lidar_handler_->til();

  cov_.setZero();
  cov_.diagonal().setOnes();
  const auto livo_config = config["livo"];
  cov_.block<3, 3>(0, 0) *= livo_config["init_cov_rot"].as<double>();
  cov_.block<3, 3>(3, 3) *= livo_config["init_cov_pos"].as<double>();
  cov_.block<3, 3>(6, 6) *= livo_config["init_cov_vel"].as<double>();
  cov_.block<3, 3>(9, 9) *= livo_config["init_cov_bg"].as<double>();
  cov_.block<3, 3>(12, 12) *= livo_config["init_cov_ba"].as<double>();
  cov_.block<2, 2>(15, 15) *= livo_config["init_cov_g"].as<double>();
  cov_.block<3, 3>(17, 17) *= livo_config["init_cov_r_i_l"].as<double>();
  cov_.block<3, 3>(20, 20) *= livo_config["init_cov_t_i_l"].as<double>();

  if (lidar_handler_->lidar_type() == "velodyne") {
    sub_lidar_ = nh.subscribe<sensor_msgs::PointCloud2>(
        lidar_topic, 200000, [this](const sensor_msgs::PointCloud2::ConstPtr& msg) {
          VelodyneCallBack(msg);
        });
  } else if (lidar_handler_->lidar_type() == "ouster") {
    sub_lidar_ = nh.subscribe<sensor_msgs::PointCloud2>(
        lidar_topic, 200000, [this](const sensor_msgs::PointCloud2::ConstPtr& msg) {
          OusterCallBack(msg);
        });
  } else if (lidar_handler_->lidar_type() == "livox") {
    sub_lidar_ = nh.subscribe<CustomMsg>(
        lidar_topic, 200000, [this](const CustomMsg::ConstPtr& msg) {
          LivoxCallBack(msg);
        });
  }
  sub_imu_ = nh.subscribe<sensor_msgs::Imu>(
      imu_topic, 200000, [this](const sensor_msgs::Imu::ConstPtr& msg) {
        ImuCallBack(msg);
      });
  sub_img_ = nh.subscribe<sensor_msgs::Image>(
      img_topic, 200000, [this](const sensor_msgs::Image::ConstPtr& msg) {
        ImageCallBack(msg);
      });

  pub_map_points_ = nh.advertise<sensor_msgs::PointCloud2>("/map_points", 100000);
  pub_map_colorpoints_ = nh.advertise<sensor_msgs::PointCloud2>("/map_colorpoints", 100000);
  pub_map_feats_ = nh.advertise<sensor_msgs::PointCloud2>("/map_feats", 100000);
  pub_map_spheres_ = nh.advertise<visualization_msgs::MarkerArray>("/map_spheres", 100000);
  pub_map_voxels_ = nh.advertise<visualization_msgs::MarkerArray>("/map_voxels", 100000);
  pub_odometry_ = nh.advertise<nav_msgs::Odometry>("/Odometry", 100000);
  pub_path_ = nh.advertise<nav_msgs::Path>("/path", 100000);

  std::ofstream fout;
  fout.open(std::string(ROOT_DIR) + "Log/traj.txt");
  fout << "#timestamp x y z q_x q_y q_z q_w" << std::endl;
  fout.close();
  fout.open(std::string(ROOT_DIR) + "Log/timelog.csv");
  fout << "imu_pre, lid_pre, cam_pre, vis_obs, lid_obs, ieskf, map_inc, total"
       << std::endl;
  fout.close();

  LOG(WARNING) << "LIV-GSM Init Succ";
}

LIVO::~LIVO() {
  if (cam_handler_) cam_handler_->SavePcd();
  lidar_handler_->SavePcd();
  std::cout << "\033[32mLIVO Destruction!\033[0m" << std::endl;
};

void LIVO::Process() {
  if (SynchronousInputMsgs()) {
    t_imu_pre = 0.;
    t_lid_pre = 0.;
    t_vis_pre = 0.;
    t_vis_obs = 0.;
    t_lid_obs = 0.;
    t_ieskf = 0.;
    t_map_inc = 0.;
    t_total = 0.;

    double t0 = omp_get_wtime();
    IeskfProcess();
    double t1 = omp_get_wtime();

    LOG(WARNING) << "[LIVO Process] package " << std::fixed << std::setprecision(6)
                 << cur_sensor_timestamp_ << " cost " << (t1 - t0) * 1000. << " ms.";

    std::ofstream fout;
    fout.open(std::string(ROOT_DIR) + "Log/traj.txt", std::ios::app);
    fout << std::fixed << std::setprecision(6) << cur_sensor_timestamp_ << " "
         << x_.pos.x() << " " << x_.pos.y() << " " << x_.pos.z() << " "
         << x_.rot.rot().coeffs().x() << " "
         << x_.rot.rot().coeffs().y() << " "
         << x_.rot.rot().coeffs().z() << " "
         << x_.rot.rot().coeffs().w() << std::endl;
    fout.close();

    fout.open(std::string(ROOT_DIR) + "Log/timelog.csv", std::ios::app);
    t_total = t_imu_pre + t_lid_pre + t_vis_pre + t_vis_obs + t_lid_obs +
              t_ieskf + t_map_inc;
    fout << t_imu_pre << "," << t_lid_pre << "," << t_vis_pre << ","
         << t_vis_obs << "," << t_lid_obs << "," << t_ieskf << ","
         << t_map_inc << "," << t_total << std::endl;
    fout.close();
  }
}

/**
 * [功能描述]：同步多传感器输入消息（IMU、激光雷达、相机），将时间对齐的传感器数据打包到sync_package_中
 * @return 返回true表示成功同步并打包数据；返回false表示数据不足或未准备好
 */
bool LIVO::SynchronousInputMsgs() {
  // 使用互斥锁保护共享缓冲区，防止多线程竞争
  std::lock_guard<std::mutex> lock(mtx_buffer_);
  
  // 静态变量标记是否首次处理IMU和相机数据
  static bool first_imu = true;
  static bool first_cam = true;
  
  // 记录各传感器消息的时间戳
  double lidar_msg_time = -1.;   // 激光雷达消息时间戳
  double img_msg_time = -1.;     // 图像消息时间戳
  double update_time = -1;       // 最终的更新时间戳，用于同步各传感器
  
  // 检查同步包是否已有数据，若有则返回false（需要先处理完当前包）
  if (!sync_package_.imu_msgs.empty() || sync_package_.points_msg != nullptr ||
      sync_package_.img_msg != nullptr) {
    return false;
  }
  
  // ==================== 第一步：处理首次IMU数据 ====================
  // 确保IMU和点云缓冲区不为空
  if (imu_buffer_.empty()) {
    return false;
  } else if (point_buffer_.empty()) {
    return false;
  } else if (first_imu) {
    // 首次IMU处理：丢弃所有时间戳早于首个IMU的点云数据
    while (!point_buffer_.empty()) {
      if (point_buffer_.front().time >
          imu_buffer_.front()->header.stamp.toSec()) {
        first_imu = false;  // 找到第一个晚于IMU的点云，标记首次处理完成
        break;
      }
      point_buffer_.pop_front();  // 丢弃早期点云数据
    }
    if (point_buffer_.empty()) return false;
  }
  
  // ==================== 第二步：处理相机数据 ====================
  // 判断是否使用激光雷达时间作为基准（首帧激光雷达或无相机）
  if (sync_package_.first_lidar || cam_handler_ == nullptr) {
    // 使用激光雷达时间作为更新时间
    lidar_msg_time = point_buffer_.front().timebase;
    // 检查IMU数据是否足够（最新IMU时间必须晚于激光雷达时间）
    if (imu_buffer_.back()->header.stamp.toSec() < lidar_msg_time) {
      sync_package_.clear();
      return false;
    }
    update_time = lidar_msg_time;
    sync_package_.first_lidar = false;  // 标记首帧激光雷达已处理
  } else {
    // 使用相机时间作为基准
    if (first_cam) {
      // 首次相机处理：丢弃所有时间戳早于首个点云的图像数据
      while (!img_buffer_.empty()) {
        if (img_buffer_.front()->header.stamp.toSec() > point_buffer_.front().time) {
          first_cam = false;  // 找到第一个晚于点云的图像，标记首次处理完成
          break;
        }
        img_buffer_.pop_front();  // 丢弃早期图像数据
      }
    }
    // 检查图像缓冲区是否为空
    if (img_buffer_.empty()) {
      sync_package_.clear();
      return false;
    }
    img_msg_time = img_buffer_.front()->header.stamp.toSec();
    // 检查IMU和点云数据是否足够（最新数据时间必须晚于图像时间）
    if (imu_buffer_.back()->header.stamp.toSec() < img_msg_time ||
        point_buffer_.back().time < img_msg_time) {
      sync_package_.clear();
      return false;
    }
    // 取出当前图像并从缓冲区移除
    sync_package_.img_msg = img_buffer_.front();
    img_buffer_.pop_front();
    update_time = img_msg_time;  // 使用图像时间作为更新时间
  }
  
  // ==================== 第三步：处理激光雷达点云数据 ====================
  assert(update_time > 0.);  // 确保更新时间有效
  sync_package_.points_msg.reset(new LiDARCloud);
  // 收集所有时间戳不晚于update_time的点云数据
  while (!point_buffer_.empty()) {
    if (point_buffer_.front().time > update_time) {
      break;  // 遇到晚于更新时间的点云，停止收集
    }
    sync_package_.points_msg->emplace_back(point_buffer_.front());
    point_buffer_.pop_front();
  }
  // 如果没有图像消息，则使用最后一个点云的时间作为更新时间
  if (img_msg_time < 0.) {
    update_time = sync_package_.points_msg->back().time;
  }
  
  // ==================== 第四步：处理IMU数据 ====================
  // 收集所有时间戳不晚于update_time的IMU数据（至少包含一个等于或晚于update_time的IMU）
  while (!imu_buffer_.empty()) {
    sync_package_.imu_msgs.emplace_back(imu_buffer_.front());
    if (imu_buffer_.front()->header.stamp.toSec() >= update_time) {
      break;  // 确保至少有一个IMU时间戳晚于或等于更新时间
    }
    imu_buffer_.pop_front();
  }

  // ==================== 第五步：验证并返回结果 ====================
  // 检查点云数据是否为空，若为空则同步失败
  if (sync_package_.points_msg->empty()) {
    sync_package_.clear();
    return false;
  }
  // 输出同步信息日志
  LOG(INFO) << "SynchronousInputMsgs, " << std::fixed << sync_package_.points_msg->back().time
            << ", [image]: " << img_msg_time
            << ", [update]: " << update_time
            << ", [points]: " << sync_package_.points_msg->size()
            << ", [imu]: " << sync_package_.imu_msgs.size()
            << ", [imus]: " << sync_package_.imu_msgs.front()->header.stamp.toSec()
            << " -> " << sync_package_.imu_msgs.back()->header.stamp.toSec();
  return true;  // 同步成功
}

/**
 * [功能描述]：IESKF（迭代扩展卡尔曼滤波）处理函数，融合IMU、激光雷达和相机数据进行状态估计和地图更新
 * @return 返回true表示处理成功；返回false表示数据不足或跳过处理
 * 
 * 主要流程：
 * 1. 初始化检查和点云预处理
 * 2. IMU预测传播
 * 3. 激光雷达观测更新（迭代ESKF）
 * 4. 相机观测更新（多层光度优化）
 * 5. 地图增量更新
 * 6. 发布里程计和地图信息
 */
bool LIVO::IeskfProcess() {
  // 检查IMU消息是否为空
  if (sync_package_.imu_msgs.empty()) return false;
  
  // 跳过第一帧数据包（用于初始化）
  if (first_package_) {
    first_package_ = false;
    sync_package_.clear();
    return false;
  }
  
  // ==================== 第一步：视觉未启动前的点云预处理 ====================
  // 在视觉模块启动前，过滤掉距离传感器过近的点云（避免自车点云干扰）
  if (!start_visual_) {
    LiDARCloud::Ptr filter_points{new LiDARCloud()};
    filter_points->reserve(sync_package_.points_msg->size());
    // 过滤距离小于1.5米的点云
    for (const auto& pt : sync_package_.points_msg->points) {
      if (std::hypot(pt.x, pt.y, pt.z) < 1.5) continue;  // 计算欧氏距离并过滤近点
      filter_points->emplace_back(pt);
    }
    sync_package_.points_msg = filter_points;
    // 当位置估计移动超过初始化距离后，启动视觉模块
    if (x_.pos.norm() > init_distance_) start_visual_ = true;
  }

  // ==================== 第二步：确定更新时间戳 ====================
  // 根据是否有图像消息，选择更新时间（有图像用图像时间，否则用点云时间）
  double update_time = sync_package_.img_msg == nullptr
                           ? sync_package_.points_msg->back().time
                           : sync_package_.img_msg->header.stamp.toSec();
  
  // ==================== 第三步：遍历IMU消息进行预测和更新 ====================
  for (int32_t i = 0; i < sync_package_.imu_msgs.size(); ++i) {
    const auto& cur_imu_msg = sync_package_.imu_msgs.at(i);
    const double imu_msg_time = cur_imu_msg->header.stamp.toSec();
    
    // 情况1：IMU未初始化完成
    if (!imu_handler_->ImuInit(cur_imu_msg, &x_, &cov_)) {
      sync_package_.imu_states.clear();
      cur_sensor_timestamp_ = imu_msg_time;
      // 保存当前IMU状态到状态队列
      imu_handler_->InsertImuState(cur_imu_msg, x_, cov_, imu_msg_time,
                                   &sync_package_.imu_states);
    } 
    // 情况2：IMU时间早于或等于更新时间，进行正常的IMU预测传播
    else if (imu_msg_time <= update_time) {
      cur_sensor_timestamp_ = imu_msg_time;
      // IMU预测：更新状态x_和协方差cov_
      imu_handler_->ImuPredict(imu_msg_time, true, cur_imu_msg, &x_,
                               &cov_, &sync_package_.imu_states);
      LOG(INFO) << "  [imu propagation]: " << std::fixed << imu_msg_time;
    } 
    // 情况3：IMU时间晚于更新时间，需要在更新时间点进行观测更新
    else {
      cur_sensor_timestamp_ = update_time;
      // 将IMU预测到更新时间点（插值预测）
      imu_handler_->ImuPredict(update_time, false, cur_imu_msg, &x_,
                               &cov_, &sync_package_.imu_states);
      LOG(INFO) << "  [ieskd update]: " << std::fixed << update_time;

      // ==================== 第四步：输入激光雷达和相机数据 ====================
      // 将点云数据和IMU状态队列输入到激光雷达处理器
      lidar_handler_->InputScan(sync_package_.points_msg, sync_package_.imu_states, x_);
      // 如果有相机，将图像和世界坐标系点云输入到相机处理器
      if (cam_handler_) {
        cam_handler_->InputImage(sync_package_.img_msg, lidar_handler_->scan_world(), x_);
      }
      
      // ==================== 第五步：地图初始化阶段 ====================
      // 在地图为空或初始化次数未达标时，直接进行地图增量更新（不进行IESKF更新）
      if (map_->empty() || map_init_iter_ < map_init_times_) {
        HybridCloud::Ptr hybrid_cloud = lidar_handler_->MapIncremental(x_);
        // 如果有相机，将点云渲染到图像平面
        if (cam_handler_ != nullptr) cam_handler_->RenderScan(x_, hybrid_cloud);
        map_->InsertPoints(hybrid_cloud);  // 插入点云到地图
        ++map_init_iter_;
        ++i;
        continue;  // 跳过IESKF更新，进入下一个IMU消息
      } else {
        sync_package_.first_lidar = false;  // 标记地图初始化完成
      }

      // ==================== 第六步：准备IESKF迭代参数 ====================
      const int32_t lidar_iter_times = lidar_handler_->iter_times();  // 激光雷达迭代次数
      const int32_t cam_iter_times = cam_handler_ != nullptr ? cam_handler_->iter_times() : 0;  // 相机迭代次数
      const int32_t optic_layers = cam_handler_ != nullptr ? cam_handler_->optical_layers() : 0;  // 光度金字塔层数
      // 定义雅可比矩阵（h）、残差向量（r）和协方差向量（c）
      Eigen::MatrixXf h_lidar, h_cam;  // 雅可比矩阵：n*6（旋转3维 + 位置3维）
      Eigen::VectorXf r_lidar, r_cam;  // 残差向量
      Eigen::VectorXf c_lidar, c_cam;  // 协方差对角元素

      // ==================== 第七步：激光雷达IESKF迭代更新 ====================
      predict_x_ = x_;      // 保存预测状态
      predict_cov_ = cov_;  // 保存预测协方差
      // 迭代优化激光雷达观测
      for (int32_t liter = 0; liter < lidar_iter_times; ++liter) {
        // 计算激光雷达观测的雅可比矩阵、残差和协方差
        if (lidar_handler_->Observation(x_, true, &h_lidar, &r_lidar, &c_lidar)) {
          const auto& t1 = omp_get_wtime();
          IeskfUpdate(h_lidar, r_lidar, c_lidar);  // IESKF更新状态x_和协方差cov_
          const auto& t2 = omp_get_wtime();
          t_ieskf += (t2 - t1) * 1000.;  // 累计IESKF更新耗时（毫秒）
        }
      }

      // ==================== 第八步：激光雷达地图增量更新 ====================
      const auto& t_lid_map_inc_begin = omp_get_wtime();
      // 根据更新后的状态生成混合点云（点云+线特征）
      HybridCloud::Ptr hybrid_cloud = lidar_handler_->MapIncremental(x_);
      const auto& t_lid_map_inc_end = omp_get_wtime();
      t_map_inc += (t_lid_map_inc_end - t_lid_map_inc_begin) * 1000.;  // 累计地图增量耗时（毫秒）

      // ==================== 第九步：相机IESKF多层迭代更新 ====================
      predict_x_ = x_;      // 保存预测状态
      predict_cov_ = cov_;  // 保存预测协方差
      // 从粗到细遍历光度金字塔层级（从最高层到最低层）
      for (int32_t layer = optic_layers - 1; layer >= 0; --layer) {
        // 在每一层进行多次迭代优化
        for (int32_t citer = 0; citer < cam_iter_times; ++citer) {
          // 计算相机观测的雅可比矩阵、残差和协方差
          if (cam_handler_ != nullptr &&
              cam_handler_->Observation(x_, layer, &h_cam, &r_cam, &c_cam)) {
            const auto& t1 = omp_get_wtime();
            IeskfUpdate(h_cam, r_cam, c_cam);  // IESKF更新状态x_和协方差cov_
            const auto& t2 = omp_get_wtime();
            t_ieskf += (t2 - t1) * 1000.;  // 累计IESKF更新耗时（毫秒）
          }
        }
      }

      // ==================== 第十步：相机地图增量更新 ====================
      const auto& t_cam_map_inc_begin = omp_get_wtime();
      // 将混合点云渲染到图像平面，建立点云与像素的对应关系
      if (cam_handler_ != nullptr) cam_handler_->RenderScan(x_, hybrid_cloud);
      map_->InsertPoints(hybrid_cloud);  // 插入几何点云到地图
      // 提取并插入视觉特征（光度信息）到地图
      if (cam_handler_ != nullptr) {
        VoxelVisualPtr vis_cloud = cam_handler_->MapIncremental(x_, hybrid_cloud);
        map_->InsertVisFeats(vis_cloud);  // 插入视觉特征到体素地图
      }
      const auto& t_cam_map_inc_end = omp_get_wtime();
      t_map_inc += (t_cam_map_inc_end - t_cam_map_inc_begin) * 1000.;  // 累计地图增量耗时（毫秒）

      // ==================== 第十一步：更新IMU状态队列 ====================
      sync_package_.imu_states.clear();
      // 在更新时间点插入新的IMU状态
      imu_handler_->InsertImuState(cur_imu_msg, x_, cov_, update_time,
                                   &sync_package_.imu_states);

      // ==================== 第十二步：发布结果 ====================
      lidar_handler_->Publish();    // 发布激光雷达相关话题
      if (cam_handler_) cam_handler_->Publish();  // 发布相机相关话题
      PublishPath();        // 发布轨迹路径
      PublishOdometry();    // 发布里程计信息
      PublishHybridMap();   // 发布混合地图

      // 将更新时间设为无穷大，防止重复更新
      update_time = std::numeric_limits<double>::infinity();
    }
  }
  
  // 清空同步包，准备接收下一帧数据
  sync_package_.clear();

  return true;  // 处理成功
}

bool LIVO::IeskfUpdate(const Eigen::MatrixXf& h, const Eigen::VectorXf& r,
                       const Eigen::VectorXf& c) {
  cov_ = predict_cov_;
  Eigen::Matrix<float, Ikfom::kStateDof, 1> dx = x_ - predict_x_;
  // compute rot jacobian error-state-iter-i+i / error-state-iter-i
  // const Eigen::Vector3f& delta_rot = dx.block<3, 1>(0, 0);
  // const Eigen::Matrix3f& jacobian_rot = lie_algebra::RightJacobian(delta_rot);
  // dx.block<3, 1>(0, 0) = jacobian_rot * dx.block<3, 1>(0, 0);
  // cov_.block<3, Ikfom::kStateDof>(0, 0) =
  //     jacobian_rot * cov_.block<3, Ikfom::kStateDof>(0, 0);
  // cov_.block<Ikfom::kStateDof, 3>(0, 0) =
  //     cov_.block<Ikfom::kStateDof, 3>(0, 0) * jacobian_rot.transpose();
  // compute grav jacobian error-state-iter-i+i / error-state-iter-i
  // const Eigen::Vector2f& delta_grav = dx.block<2, 1>(15, 0);
  // const Eigen::Matrix2f& jacobian_grav = x_.grav.S2_Nx_yy() *
  //                                        predict_x_.grav.S2_Mx(delta_grav);
  // dx.block<2, 1>(15, 0) = jacobian_grav * dx.block<2, 1>(15, 0);
  // cov_.block<2, Ikfom::kStateDof>(15, 0) =
  //     jacobian_grav * cov_.block<2, Ikfom::kStateDof>(15, 0);
  // cov_.block<Ikfom::kStateDof, 2>(0, 15) =
  //     cov_.block<Ikfom::kStateDof, 2>(0, 15) * jacobian_grav.transpose();
  // compute kalman gain
  Eigen::MatrixXf htRinv = h.transpose();
  Ikfom::IkfomCovMat hth = Ikfom::IkfomCovMat::Zero();
  for (int32_t col_idx = 0; col_idx < htRinv.cols(); ++col_idx)
    htRinv.col(col_idx) /= c.row(col_idx)(0);
  hth.block<6, 6>(0, 0) += htRinv * h;
  const Ikfom::IkfomCovMat& P_tmp = cov_.inverse() + hth;
  const Ikfom::IkfomCovMat& P_tmp_inv = P_tmp.inverse();
  Eigen::Matrix<float, Ikfom::kStateDof, 1> K_x;
  K_x.setZero();
  K_x += P_tmp_inv.block<Ikfom::kStateDof, 6>(0, 0) * htRinv * r;
  const Ikfom::IkfomCovMat& K_H = P_tmp_inv * hth;
  const Eigen::Matrix<float, Ikfom::kStateDof, 1>& dx_new =
      K_x + (K_H - Ikfom::IkfomCovMat::Identity()) * dx;
  x_ += dx_new;
  cov_ = (Ikfom::IkfomCovMat::Identity() - K_H) * cov_;
  Eigen::Vector3f drot = dx_new.block<3, 1>(0, 0);
  Eigen::Vector3f dtrans = dx_new.block<3, 1>(3, 0);
  if ((drot.norm() * 57.3 < 0.01) && (dtrans.norm() * 100 < 0.015)) {
    return true;
  }
  return false;
}

}  // namespace livo

/* vim: set expandtab ts=2 sw=2 sts=2 tw=100: */
