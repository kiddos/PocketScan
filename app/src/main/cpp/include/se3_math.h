#pragma once

#include <Eigen/Dense>

namespace pocketscan {

/**
 * Computes the 3x3 skew-symmetric matrix [w]_x such that [w]_x * v = w x v.
 */
Eigen::Matrix3d SkewSymmetric(const Eigen::Vector3d& w);

/**
 * Exponential map exp(xi) from se(3) [tx, ty, tz, rx, ry, rz]^T to SE(3) (4x4 double).
 */
Eigen::Matrix4d ExpSe3(const Eigen::Matrix<double, 6, 1>& xi);

/**
 * Logarithm map log(T) from SE(3) (4x4 double) to se(3) [tx, ty, tz, rx, ry, rz]^T.
 */
Eigen::Matrix<double, 6, 1> LogSe3(const Eigen::Matrix4d& T);

/**
 * Projects a 4x4 homogeneous transform back onto SE(3) via SVD polar decomposition.
 */
Eigen::Matrix4f OrthonormalizePose(const Eigen::Matrix4f& T);

}  // namespace pocketscan
