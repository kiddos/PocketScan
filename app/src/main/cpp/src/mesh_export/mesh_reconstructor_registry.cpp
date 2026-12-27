#include "mesh_export/mesh_reconstructor.h"
#include "mesh_export/mesh_export_log.h"

#include "mesh_export/cutaway_solid_reconstructor.h"
#include "mesh_export/solidified_shell_reconstructor.h"
#include "mesh_export/standard_tsdf_reconstructor.h"
#include "mesh_export/tabletop_solid_reconstructor.h"

namespace pocketscan {

MeshReconstructorRegistry& MeshReconstructorRegistry::Default() {
    static MeshReconstructorRegistry registry;
    static const bool initialized = [] {
        registry.Register(std::make_shared<StandardTsdfReconstructor>());
        registry.Register(std::make_shared<TabletopSolidReconstructor>());
        registry.Register(std::make_shared<SolidifiedShellReconstructor>());
        registry.Register(std::make_shared<CutawaySolidReconstructor>());
        return true;
    }();
    (void)initialized;
    return registry;
}

void MeshReconstructorRegistry::Register(std::shared_ptr<const IMeshReconstructor> reconstructor) {
    if (!reconstructor) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    reconstructors_[reconstructor->Mode()] = std::move(reconstructor);
}

std::shared_ptr<const IMeshReconstructor> MeshReconstructorRegistry::Find(
    MeshExportMode mode) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = reconstructors_.find(mode);
    if (it == reconstructors_.end()) {
        return nullptr;
    }
    return it->second;
}

std::shared_ptr<open3d::geometry::TriangleMesh> MeshReconstructorRegistry::Reconstruct(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportContext& ctx) const {
    std::shared_ptr<const IMeshReconstructor> reconstructor;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = reconstructors_.find(ctx.options.mode);
        if (it == reconstructors_.end()) {
            POCKETSCAN_MESH_LOGW("MeshReconstructorRegistry: mode=%d not registered; falling back to StandardTsdf",
                                 static_cast<int>(ctx.options.mode));
            it = reconstructors_.find(MeshExportMode::kStandardTsdf);
        }
        if (it != reconstructors_.end()) {
            reconstructor = it->second;
        }
    }
    if (!reconstructor) {
        return raw_mesh;
    }
    return reconstructor->Reconstruct(std::move(raw_mesh), ctx);
}

}  // namespace pocketscan
