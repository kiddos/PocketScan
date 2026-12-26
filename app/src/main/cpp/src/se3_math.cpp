#include "se3_math.h"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace pocketscan {

Eigen::Matrix3d SkewSymmetric(const Eigen::Vector3d& w) {
    Eigen::Matrix3d S;
    S << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
        -w.y(), w.x(), 0.0;
    return S;
}

Eigen::Matrix4d ExpSe3(const Eigen::Matrix<double, 6, 1>& xi) {
    const Eigen::Vector3d v = xi.head<3>();
    const Eigen::Vector3d w = xi.tail<3>();
    const double theta = w.norm();

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d V = Eigen::Matrix3d::Identity();

    if (theta > 1e-8) {
        const Eigen::Matrix3d W = SkewSymmetric(w);
        const Eigen::Matrix3d W2 = W * W;
        const double sin_t = std::sin(theta);
        const double cos_t = std::cos(theta);
        const double theta2 = theta * theta;
        const double theta3 = theta2 * theta;

        R += (sin_t / theta) * W + ((1.0 - cos_t) / theta2) * W2;
        V += ((1.0 - cos_t) / theta2) * W + ((theta - sin_t) / theta3) * W2;
    } else {
        const Eigen::Matrix3d W = SkewSymmetric(w);
        R += W;
        V += 0.5 * W;
    }

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = V * v;
    return T;
}

Eigen::Matrix<double, 6, 1> LogSe3(const Eigen::Matrix4d& T) {
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    const Eigen::Vector3d t = T.block<3, 1>(0, 3);

    const double trace_val = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double theta = std::acos(trace_val);

    Eigen::Vector3d w = Eigen::Vector3d::Zero();
    Eigen::Matrix3d V_inv = Eigen::Matrix3d::Identity();

    if (theta > 1e-7) {
        const double factor = theta / (2.0 * std::sin(theta));
        w = Eigen::Vector3d(
            R(2, 1) - R(1, 2),
            R(0, 2) - R(2, 0),
            R(1, 0) - R(0, 1)) * factor;

        const Eigen::Matrix3d W = SkewSymmetric(w);
        const double half_theta = 0.5 * theta;
        const double cot_half = std::cos(half_theta) / std::sin(half_theta);
        V_inv += -0.5 * W + (1.0 - theta * cot_half / 2.0) / (theta * theta) * (W * W);
    } else {
        w = 0.5 * Eigen::Vector3d(
            R(2, 1) - R(1, 2),
            R(0, 2) - R(2, 0),
            R(1, 0) - R(0, 1));
        V_inv -= 0.5 * SkewSymmetric(w);
    }

    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = V_inv * t;
    xi.tail<3>() = w;
    return xi;
}

Eigen::Matrix4f OrthonormalizePose(const Eigen::Matrix4f& T) {
    Eigen::Matrix4f out = Eigen::Matrix4f::Identity();
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        T.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3f R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0.0f) {
        Eigen::Matrix3f U = svd.matrixU();
        U.col(2) *= -1.0f;
        R = U * svd.matrixV().transpose();
    }
    out.block<3, 3>(0, 0) = R;
    out.block<3, 1>(0, 3) = T.block<3, 1>(0, 3);
    return out;
}

}  // namespace pocketscan
