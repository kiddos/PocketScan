from run_office_sfm import run_office_video_sfm


def main() -> int:
    return run_office_video_sfm(
        dataset_name="office2",
        video_filename="office2.mp4",
        cam_height_m=1.45,
        roi_cam_xz_max_m=4.50,
        roi_y_min_m=-0.05,
        roi_y_max_m=2.40,
        vis_y_max_m=2.80,
        sample_stride=3,
        sfm_width=720,
        sfm_height=1280,
        high_sensitivity_sift=True,
        use_sequential_plus_loop_matching=True,
        use_global_mapping=True,
        fixed_focal_px_full=1615.05,
        min_loop_inliers=80,
    )


if __name__ == "__main__":
    raise SystemExit(main())
