#include "World.h"
#include "metal/AutoreleasePool.h"

#include "Hull.h"
#include "Mesh.h"

#include <algorithm>
#include <bit>
#include <iterator>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rbp {

namespace {

Index TakeSlot(std::vector<Index> &free, uint32_t &used, uint32_t capacity, uint32_t &overflow) {
    if (!free.empty()) {
        const Index index = free.back();
        free.pop_back();
        return index;
    }
    if (used < capacity) return used++;
    ++overflow;
    return NoIndex;
}

// Trim free tail slots so GPU dispatches do not visit them.
void TrimTail(uint32_t &used, std::vector<Index> &free, const auto &live) {
    while (used > 0 && !live(used - 1) && std::erase(free, used - 1) != 0) --used;
}

void ResetJoint(Joint &joint) {
    joint.C0Linear = joint.C0Angular = joint.LambdaLinear = joint.LambdaAngular = {};
    joint.PenaltyLinear = joint.PenaltyAngular = {1, 1, 1};
    joint.Twist = 0;
    for (auto &drive : joint.Drives) {
        drive.Lambda = drive.Began = 0;
        drive.Penalty = 1;
    }
}

using double3 = simd::double3;

void RotationMatrix(float4 q, double (&m)[3][3]) {
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    m[0][0] = 1 - 2 * (y * y + z * z), m[0][1] = 2 * (x * y - z * w), m[0][2] = 2 * (x * z + y * w);
    m[1][0] = 2 * (x * y + z * w), m[1][1] = 1 - 2 * (x * x + z * z), m[1][2] = 2 * (y * z - x * w);
    m[2][0] = 2 * (x * z - y * w), m[2][1] = 2 * (y * z + x * w), m[2][2] = 1 - 2 * (x * x + y * y);
}

struct Aggregate {
    double Volume{};
    double3 Center{0, 0, 0};
    double Tensor[3][3]{};
};

Aggregate WeighChildren(const Shape &compound, std::span<const float3> vertices, std::span<const Shape> shapes, std::span<const Index> children) {
    if (compound.FirstVertex > children.size() || compound.VertexCount > children.size() - compound.FirstVertex)
        throw std::invalid_argument("Compound mass properties require its child-index pool.");
    std::vector<Aggregate> pieces;
    pieces.reserve(compound.VertexCount);
    Aggregate whole;
    double3 moment{0, 0, 0};
    for (uint32_t i = 0; i < compound.VertexCount; ++i) {
        const Index child = ChildOf(compound, i, children.data());
        if (child == NoIndex || child >= shapes.size()) break;
        const Shape &piece = shapes[child];
        const BodyMass own = MassProperties(piece, 1, vertices, shapes);
        if (!(own.InvMass > 0)) continue;
        Aggregate &mass = pieces.emplace_back();
        mass.Volume = 1 / double(own.InvMass);

        const float3 at = piece.Local.Position;
        mass.Center = double3{at.x, at.y, at.z};
        double turn[3][3];
        RotationMatrix(piece.Local.Orientation, turn);
        const float3 inverse = own.InvInertiaLocal;
        const double3 diagonal{inverse.x > 0 ? 1 / double(inverse.x) : 0, inverse.y > 0 ? 1 / double(inverse.y) : 0, inverse.z > 0 ? 1 / double(inverse.z) : 0};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k) mass.Tensor[r][c] += turn[r][k] * diagonal[k] * turn[c][k];
        moment += mass.Volume * mass.Center;
        whole.Volume += mass.Volume;
    }
    if (whole.Volume <= 0) return whole;
    whole.Center = moment / whole.Volume;
    for (const Aggregate &mass : pieces) {
        const double3 offset = mass.Center - whole.Center;
        const double square = dot(offset, offset);
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k)
                whole.Tensor[r][k] += mass.Tensor[r][k] + mass.Volume * ((r == k ? square : 0) - offset[r] * offset[k]);
    }
    return whole;
}

struct ShapeFace {
    uint32_t Index;
    float3 Normal;
    float Offset;
    std::vector<float3> Corner;
    float Radius = 0;
};

std::vector<ShapeFace> ShapeFaces(const Shape &shape, Pose local, std::span<const float3> vertices, std::span<const HullFace> faces) {
    std::vector<ShapeFace> out;
    if (shape.Kind == ShapeBox) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            const uint32_t u = (axis + 1) % 3, v = (axis + 2) % 3;
            for (const bool positive : {false, true}) {
                float3 outward{0, 0, 0};
                outward[axis] = positive ? 1.f : -1.f;
                ShapeFace face{.Index = BoxFaceIndex(axis, positive), .Normal = Rotate(local.Orientation, outward)};
                for (const auto [a, b] : {std::pair{-1.f, -1.f}, std::pair{1.f, -1.f}, std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}}) {
                    float3 corner = shape.HalfExtents * outward;
                    corner[u] = a * shape.HalfExtents[u];
                    corner[v] = b * shape.HalfExtents[v];
                    face.Corner.push_back(WorldPoint(local, corner));
                }
                face.Offset = dot(face.Normal, face.Corner[0]);
                out.push_back(std::move(face));
            }
        }
    } else if (shape.Kind == ShapeCylinder) {
        for (uint32_t end = 0; end < 2; ++end) {
            const float3 normal = Rotate(local.Orientation, float3{0, end ? 1.f : -1.f, 0});
            const float3 center = local.Position + shape.HalfExtents.y * normal;
            out.push_back({.Index = end, .Normal = normal, .Offset = dot(normal, center), .Corner = {center}, .Radius = shape.HalfExtents.x});
        }
    } else if (shape.Kind == ShapeHull) {
        for (uint32_t f = 0; f < shape.FaceCount && f < MaxInternalFaces; ++f) {
            const HullFace &held = faces[shape.FirstFace + f];
            ShapeFace face{.Index = f, .Normal = Rotate(local.Orientation, held.Normal)};
            for (uint32_t i = 0; i < held.Count; ++i) face.Corner.push_back(WorldPoint(local, vertices[shape.FirstVertex + held.Corner[i]]));
            if (face.Corner.size() < 3) continue;
            face.Offset = dot(face.Normal, face.Corner[0]);
            out.push_back(std::move(face));
        }
    }

    return out;
}

bool Within(const ShapeFace &inner, const ShapeFace &outer, float tolerance) {
    if (outer.Radius > 0) {
        for (const float3 corner : inner.Corner)
            if (simd::length(corner - outer.Corner[0]) + inner.Radius > outer.Radius + tolerance) return false;
        return true;
    }
    float3 centre{0, 0, 0};
    for (const float3 corner : outer.Corner) centre += corner;
    centre /= float(outer.Corner.size());
    for (size_t e = 0; e < outer.Corner.size(); ++e) {
        const float3 from = outer.Corner[e], to = outer.Corner[(e + 1) % outer.Corner.size()];
        const float3 inward = cross(outer.Normal, to - from);
        const float span = simd::length(inward);
        if (span < 1e-12f) continue;
        const float sign = dot(inward, centre - from) >= 0 ? 1.f : -1.f;
        for (const float3 corner : inner.Corner)
            if (sign * dot(inward, corner - from) / span < inner.Radius - tolerance) return false;
    }
    return true;
}

// Compares only pieces whose bounds touch, swept along x.
// A buried face lies within the opposing face up to the tolerance and the normals' tilt, so the bounds grow by both.
// Only pieces the predicate accepts as a pair bury each other.
std::vector<uint32_t> BuriedFaces(std::span<const std::vector<ShapeFace>> pieces, auto &&comparable) {
    float scale = 1e-6f;
    for (const auto &piece : pieces)
        for (const ShapeFace &face : piece)
            for (const float3 corner : face.Corner) scale = std::max(scale, simd::length(corner) + face.Radius);

    const float tolerance = 1e-5f * scale;
    // Opposing normals within the dot-product threshold tilt by at most 0.0045 radians.
    const float margin = tolerance + 0.005f * scale;
    struct Bounds {
        float3 Min, Max;
    };
    std::vector<Bounds> bounds(pieces.size(), Bounds{float3{INFINITY, INFINITY, INFINITY}, float3{-INFINITY, -INFINITY, -INFINITY}});
    for (size_t i = 0; i < pieces.size(); ++i)
        for (const ShapeFace &face : pieces[i])
            for (const float3 corner : face.Corner) {
                bounds[i].Min = simd::min(bounds[i].Min, corner - face.Radius - margin);
                bounds[i].Max = simd::max(bounds[i].Max, corner + face.Radius + margin);
            }
    std::vector<uint32_t> order(pieces.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::ranges::sort(order, {}, [&](uint32_t i) { return bounds[i].Min.x; });

    std::vector<uint32_t> masks(pieces.size(), 0);
    const auto bury = [&](uint32_t i, uint32_t j) {
        if (!comparable(i, j)) return;
        for (const ShapeFace &mine : pieces[i])
            for (const ShapeFace &theirs : pieces[j]) {
                if (dot(mine.Normal, theirs.Normal) > -0.99999f) continue;
                if (std::abs(mine.Offset + theirs.Offset) > tolerance) continue;
                if (Within(mine, theirs, tolerance)) masks[i] |= 1u << mine.Index;
            }
    };
    for (uint32_t a = 0; a < order.size(); ++a) {
        const auto i = order[a];
        for (uint32_t b = a + 1; b < order.size() && bounds[order[b]].Min.x <= bounds[i].Max.x; ++b) {
            const auto j = order[b];
            if (bounds[j].Min.y > bounds[i].Max.y || bounds[i].Min.y > bounds[j].Max.y || bounds[j].Min.z > bounds[i].Max.z || bounds[i].Min.z > bounds[j].Max.z) continue;
            bury(i, j);
            bury(j, i);
        }
    }
    return masks;
}
} // namespace

BodyMass MassProperties(const Shape &shape, float density, std::span<const float3> shape_vertices, std::span<const Shape> shapes, std::span<const Index> children) {
    constexpr float Pi = std::numbers::pi_v<float>;

    if (shape.Kind == ShapePlane || shape.Kind == ShapeMesh || density <= 0) return StaticMass;

    if (shape.Kind == ShapeCompound) {
        const Aggregate whole = WeighChildren(shape, shape_vertices, shapes, children);
        if (whole.Volume <= 0) return StaticMass;
        if (shape.VertexCount == 1) {
            const Shape &child = shapes[ChildOf(shape, 0, children.data())];
            if (simd::all(child.Local.Position == IdentityPose.Position) && simd::all(child.Local.Orientation == IdentityPose.Orientation))
                return MassProperties(child, density, shape_vertices, shapes, children);
        }
        const double3 moments = DiagonalizeSymmetric(whole.Tensor).Values;
        return {.InvInertiaLocal = 1 / (float3{float(moments.x), float(moments.y), float(moments.z)} * density), .InvMass = 1 / float(whole.Volume * density)};
    }

    if (shape.Kind == ShapeHull) {
        const CookedHull cooked = CookHull(shape_vertices.subspan(shape.FirstVertex, shape.VertexCount));
        if (cooked.Vertices.empty()) return StaticMass;
        return {.InvInertiaLocal = 1 / (cooked.Inertia * density), .InvMass = 1 / (cooked.Volume * density)};
    }

    if (shape.Kind == ShapeCylinder) {
        const float radius = shape.HalfExtents.x, half = shape.HalfExtents.y;
        const float mass = density * Pi * radius * radius * 2 * half;
        const float along = mass * radius * radius / 2;
        const float across = mass * (radius * radius / 4 + half * half / 3);
        return {.InvInertiaLocal = 1 / float3{across, along, across}, .InvMass = 1 / mass};
    }

    if (shape.Kind == ShapeCapsule) {
        const float radius = shape.Radius, half = shape.HalfExtents.y;
        const float cylinder = density * Pi * radius * radius * 2 * half;
        const float caps = density * 4.f / 3 * Pi * radius * radius * radius;
        const float along = cylinder * radius * radius / 2 + caps * 2.f / 5 * radius * radius;
        const float across = cylinder * (radius * radius / 4 + half * half / 3) +
            caps * (2.f / 5 * radius * radius + half * half + 3.f / 4 * half * radius);
        return {.InvInertiaLocal = 1 / float3{across, along, across}, .InvMass = 1 / (cylinder + caps)};
    }

    if (shape.Kind == ShapeSphere) {
        const float radius = shape.Radius;
        const float mass = density * 4.f / 3 * Pi * radius * radius * radius;
        const float inertia = 2.f / 5 * mass * radius * radius;
        return {.InvInertiaLocal = 1 / float3{inertia, inertia, inertia}, .InvMass = 1 / mass};
    }

    const float3 extents = 2 * shape.HalfExtents;
    const float mass = density * extents.x * extents.y * extents.z;

    const float3 squared = extents * extents;
    const float3 inertia = mass / 12 * float3{squared.y + squared.z, squared.x + squared.z, squared.x + squared.y};
    return {.InvInertiaLocal = 1 / inertia, .InvMass = 1 / mass};
}

BodyMass World::ShapeOrAuthoredMass(Index shape, float density, std::optional<AuthoredMass> authored) const {
    if (authored) {
        const auto [mass, inertia] = *authored;
        return {.InvInertiaLocal = {inertia.x > 0 ? 1 / inertia.x : 0, inertia.y > 0 ? 1 / inertia.y : 0, inertia.z > 0 ? 1 / inertia.z : 0}, .InvMass = mass > 0 ? 1 / mass : 0};
    }
    return shape == NoIndex ? StaticMass : MassProperties(Shapes[shape], density, ShapeVertices.All(), Shapes.All(), CompoundChildren.All());
}

// Offset collider frames require authored body-frame mass properties.
bool World::OffsetNeedsAuthoredMass(Index shape, const BodyMass &mass, bool authored) const {
    if (authored || shape == NoIndex || !Moves(mass)) return false;
    const auto [at, turn] = Shapes[shape].Local;
    return at.x != 0 || at.y != 0 || at.z != 0 || turn.x != 0 || turn.y != 0 || turn.z != 0;
}

namespace {
template<typename T> void MakeBuffer(mtl::Buffer<T> &buffer, uint32_t capacity, MTL::Device *device, MTL::ResidencySet *residency) {
    buffer = {device, capacity};
    std::ranges::fill(buffer.All(), T{});
    residency->addAllocation(buffer.Handle.get());
}
} // namespace

World::World(const mtl::Context &context, WorldLimits limits) {
    const mtl::AutoreleasePool pool;
    auto queue = context.Queue;
    auto *device = context.Device.get();
    // Metal 4 requires explicit residency for every resource a shader can reach.
    NS::Error *error{};
    auto residency = NS::TransferPtr(device->newResidencySet(mtl::Make<MTL::ResidencySetDescriptor>().get(), &error));

    const auto make_buffer = [&](auto &buffer, uint32_t capacity) { MakeBuffer(buffer, capacity, device, residency.get()); };
    make_buffer(Poses, limits.Bodies);
    make_buffer(Velocities, limits.Bodies);
    make_buffer(Masses, limits.Bodies);
    make_buffer(BodyShapes, limits.Bodies);
    make_buffer(Shapes, limits.Shapes);
    make_buffer(ShapeVertices, limits.ShapeVertices);
    make_buffer(HullFaces, limits.HullFaces);
    make_buffer(Triangles, limits.Triangles);
    make_buffer(BvhNodes, limits.BvhNodes);
    make_buffer(Materials, limits.Bodies);
    make_buffer(CompoundChildren, limits.CompoundChildren);
    make_buffer(Filters, limits.Bodies);
    make_buffer(Excluded, limits.Bodies + 1 + 6 * (limits.Joints + limits.ExcludedPairs));
    PairLimit = limits.ExcludedPairs;
    make_buffer(JointIncidence, limits.Bodies + 1 + 2 * limits.Joints);
    make_buffer(Bounds, limits.Bodies);
    make_buffer(BoundsReductions, RadixBlocks(limits.Bodies) + 1);
    make_buffer(BroadPhaseNodes, 2 * limits.Bodies);
    make_buffer(BroadPhaseKeys, 2 * limits.Bodies);
    make_buffer(BroadPhaseScratch, limits.Bodies + RadixBlocks(limits.Bodies) * RadixBins);
    make_buffer(InitialPoses, limits.Bodies);
    make_buffer(Displacements, limits.Bodies);
    make_buffer(InertialPoses, limits.Bodies);
    make_buffer(PreviousVelocities, limits.Bodies);
    make_buffer(Iterates, limits.Bodies);
    make_buffer(RestPoses, limits.Bodies);
    make_buffer(Quiet, limits.Bodies);
    make_buffer(NextQuiet, limits.Bodies);
    make_buffer(Colors, limits.Bodies);
    make_buffer(NextColors, limits.Bodies);
    make_buffer(Contacts, limits.Bodies * ContactsPerBody);
    make_buffer(Incoming, limits.Bodies);
    make_buffer(IncomingSlots, limits.Bodies * ContactsPerBody);
    make_buffer(ContactEvents, limits.Bodies * EventsPerBody);
    make_buffer(ContactEventCounts, limits.Bodies);
    make_buffer(ContactRefusals, limits.Bodies);
    make_buffer(Joints, limits.Joints);

    std::ranges::fill(Excluded.All().first(limits.Bodies + 1), limits.Bodies + 1);
    std::ranges::fill(JointIncidence.All().first(limits.Bodies + 1), limits.Bodies + 1);

    for (auto *buffer : {&BodyShapes, &IncomingSlots}) std::ranges::fill(buffer->All(), NoIndex);

    VertexPool.Capacity = limits.ShapeVertices;
    FacePool.Capacity = limits.HullFaces;
    TrianglePool.Capacity = limits.Triangles;
    NodePool.Capacity = limits.BvhNodes;
    ChildPool.Capacity = limits.CompoundChildren;
    LiveBodies.assign(limits.Bodies, 0);
    LiveShapes.assign(limits.Shapes, 0);
    LiveJoints.assign(limits.Joints, 0);
    WeldedShapes.assign(limits.Bodies, NoIndex);
    Spawns.assign(limits.Bodies, 0);
    residency->commit();
    residency->requestResidency();
    queue->addResidencySet(residency.get());
    Queue = std::move(queue);
    Residency = std::move(residency);
}

World::~World() {
    const mtl::AutoreleasePool pool;
    if (Queue && Residency) {
        Queue->removeResidencySet(Residency.get());
        mtl::Drain(Queue.get());
    }
    mtl::AutoreleasePool::Release(Queue, Residency);
}

World &World::operator=(World &&other) noexcept {
    if (this != &other) {
        this->~World();
        std::construct_at(this, std::move(other));
    }
    return *this;
}

Index World::RunPool::Take(uint32_t count) {
    for (auto run = Free.begin(); run != Free.end(); ++run) {
        if (run->Count < count) continue;
        const Index start = run->Start;
        if (run->Count == count) Free.erase(run);
        else *run = {start + count, run->Count - count};
        return start;
    }
    if (Used + count > Capacity) return NoIndex;
    const Index start = Used;
    Used += count;
    return start;
}

void World::RunPool::Give(Index start, uint32_t count) {
    if (count == 0 || start == NoIndex) return;

    if (start + count == Used) {
        Used = start;
        while (!Free.empty() && Free.back().Start + Free.back().Count == Used) {
            Used = Free.back().Start;
            Free.pop_back();
        }
        return;
    }
    const auto at = std::ranges::lower_bound(Free, start, {}, &Run::Start);
    const auto run = Free.insert(at, {start, count});

    const auto next = run + 1;
    if (next != Free.end() && run->Start + run->Count == next->Start) {
        run->Count += next->Count;
        Free.erase(next);
    }
    if (run != Free.begin() && (run - 1)->Start + (run - 1)->Count == run->Start) {
        (run - 1)->Count += run->Count;
        Free.erase(run);
    }
}

void World::Wake(Index body) {
    Quiet[body] = 0;
    for (uint32_t i = 0; i < ContactsPerBody; ++i) {
        const Contact &contact = Contacts[body * ContactsPerBody + i];
        if (contact.Active) Quiet[contact.BodyB] = 0;
    }
    const Adjacency incoming = Incoming[body];
    for (uint32_t i = 0; i < incoming.Count; ++i) {
        const Contact &contact = Contacts[IncomingSlots[incoming.Start + i]];
        if (contact.Active) Quiet[contact.BodyA] = 0;
    }
}

void World::ResetDynamics() {
    for (Index body = 0; body < NumBodies; ++body) {
        PreviousVelocities[body] = Velocities[body];
        InitialPoses[body] = InertialPoses[body] = RestPoses[body] = Poses[body];
        Displacements[body] = {};
        Iterates[body] = {};
        Quiet[body] = NextQuiet[body] = Colors[body] = NextColors[body] = 0;
        Incoming[body] = {};
        ContactEventCounts[body] = ContactRefusals[body] = 0;
    }
    const auto contacts = NumBodies * ContactsPerBody;
    for (auto *buffer : {&Contacts, &SensorContacts})
        if (buffer->Handle) std::ranges::fill(buffer->All().first(contacts), Contact{});
    std::ranges::fill(IncomingSlots.All().first(contacts), NoIndex);
    if (SensorRefusals.Handle) std::ranges::fill(SensorRefusals.All().first(NumBodies), 0);
    bool restored = false;
    for (Index index = 0; index < NumJoints; ++index) {
        ResetJoint(Joints[index]);
        if (LiveJoints[index] && std::exchange(Joints[index].Broken, 0u)) restored |= EngageJoint(index);
    }
    if (restored) RebuildExcluded();
    Changes.clear();
    SensorOverlaps.clear();
    SensorChanges.clear();
    CompletedSteps = 0;
    ReclaimBodies();
}

void World::ReclaimBodies() {
    FreeBodies.append_range(RetiredBodies);
    RetiredBodies.clear();
    TrimTail(NumBodies, FreeBodies, [this](Index at) { return LiveBodies[at] != 0; });
}

// Host removals can invalidate incoming adjacency, so scan contact storage directly.
void World::EndContacts(std::span<const uint8_t> removed, std::span<const Index> bodies) {
    EndSensorOverlaps(removed);
    const auto end = [this](Contact &contact) {
        if (TrackContacts)
            Changes.push_back({
                .A = IdOf(contact.BodyA),
                .B = IdOf(contact.BodyB),
                .Feature = contact.Feature,
                .SubShape = contact.SubShape,
                .SubShapeA = contact.SubShapeA,
                .Children = contact.Children,
                .Kind = ContactRemoved,
                .Step = CompletedSteps,
            });
        contact.Active = false;
    };
    for (const Index body : bodies) {
        for (uint32_t i = 0; i < ContactsPerBody; ++i) {
            Contact &contact = Contacts[body * ContactsPerBody + i];
            if (!contact.Active) break;
            end(contact);
        }
    }
    for (Index owner = 0; owner < NumBodies; ++owner) {
        if (removed[owner]) continue;
        const auto run = Contacts.All().subspan(owner * ContactsPerBody, ContactsPerBody);
        uint32_t count = 0;
        while (count < ContactsPerBody && run[count].Active) ++count;
        for (uint32_t i = 0; i < count;) {
            if (!removed[run[i].BodyB]) {
                ++i;
                continue;
            }
            end(run[i]);
            run[i] = run[--count];
            run[count].Active = false;
        }
    }
}

void World::RefreshFilters() { RefreshFilters(Filters.All()); }

void World::RefreshFilters(std::span<Filter> resolved) const {
    for (Index body = 0; body < NumBodies; ++body) {
        if (!Alive(body)) continue;
        Filter &filter = resolved[body];
        filter.Aggregate = {filter.Layer, filter.Collides};
        filter.Mixed = 0;
        const Index index = BodyShapes[body];
        if (index == NoIndex) continue;
        const Shape &shape = Shapes[index];
        const CollisionMask inherited = ResolveFilter(shape, filter.Aggregate);
        filter.Aggregate = inherited;
        if (shape.Kind != ShapeCompound) continue;
        filter.Aggregate = {0, 0};
        CollisionMask first{};
        for (uint32_t i = 0; i < shape.VertexCount; ++i) {
            const CollisionMask leaf = ResolveFilter(Shapes[Child(index, i)], inherited);
            if (i == 0) first = leaf;
            filter.Mixed |= !SameMask(first, leaf);
            filter.Aggregate.Layer |= leaf.Layer;
            filter.Aggregate.Collides |= leaf.Collides;
        }
    }
}

void World::EnsureSensorBuffers() {
    const mtl::AutoreleasePool pool;
    if (SensorContacts.Handle) return;
    MakeBuffer(SensorContacts, Poses.Capacity * ContactsPerBody, Queue->device(), Residency.get());
    MakeBuffer(SensorRefusals, Poses.Capacity, Queue->device(), Residency.get());
    Residency->commit();
}

void World::EndSensorOverlaps(std::span<const uint8_t> removed) {
    if (!SensorContacts.Handle) return;
    std::erase_if(SensorOverlaps, [&](const SensorOverlap &pair) {
        if (!removed[pair.A.Slot] && !removed[pair.B.Slot]) return false;
        if (TrackSensors) SensorChanges.push_back({pair, false});
        return true;
    });
    for (Index owner = 0; owner < NumBodies; ++owner) {
        const auto run = SensorContacts.All().subspan(owner * ContactsPerBody, ContactsPerBody);
        const auto ended = std::ranges::remove_if(run, [&](const Contact &contact) {
            return !contact.Active || removed[contact.BodyA] || removed[contact.BodyB];
        });
        for (Contact &contact : ended) contact.Active = 0;
    }
}

void World::UpdateSensorOverlaps(const StepSnapshot &snapshot) {
    if (SensorOverlaps.empty() && (snapshot.Counts.empty() ? !SensorContacts.Handle : snapshot.Sensors.empty())) return;
    std::vector<SensorOverlap> current;
    current.reserve(SensorOverlaps.size());
    for (Index body = 0; body < NumBodies; ++body) {
        if (!snapshot.Counts.empty()) {
            for (uint32_t i = 0; i < snapshot.Counts[body].Sensors; ++i) {
                const auto pair = snapshot.Sensors[body * ContactsPerBody + i];
                current.push_back({IdOf(pair.BodyA), IdOf(pair.BodyB), pair.Children});
            }
        } else if (SensorContacts.Handle) {
            for (uint32_t i = 0; i < ContactsPerBody; ++i) {
                const Contact &contact = SensorContacts[body * ContactsPerBody + i];
                if (!contact.Active) break;
                current.push_back({IdOf(contact.BodyA), IdOf(contact.BodyB), contact.Children});
            }
        }
    }
    if (TrackSensors) {
        for (const auto &pair : SensorOverlaps)
            if (std::ranges::find(current, pair) == current.end()) SensorChanges.push_back({pair, false});
        for (const auto &pair : current)
            if (std::ranges::find(SensorOverlaps, pair) == SensorOverlaps.end()) SensorChanges.push_back({pair, true});
    }
    SensorOverlaps = std::move(current);
}

// Live event positions correspond to the finalized contact run.
void World::DrainContactEvents(float delta_time, const StepSnapshot &snapshot) {
    if (!TrackContacts) return;
    const auto initial = snapshot.InitialPoses.empty() ? InitialPoses.All() : snapshot.InitialPoses;
    const auto poses = snapshot.Poses.empty() ? Poses.All() : snapshot.Poses;
    const auto velocities = snapshot.Velocities.empty() ? Velocities.All() : snapshot.Velocities;
    const auto side = [&](Index body, uint32_t child, float3 point, float3 anchor) -> ContactSide {
        const Index root = BodyShapes[body];
        const auto user_data = Shapes[Shapes[root].Kind == ShapeCompound ? Child(root, child) : root].UserData;
        return {initial[body], poses[body], velocities[body], point, anchor, user_data, Masses[body].InvMass};
    };
    for (Index body = 0; body < NumBodies; ++body) {
        uint32_t live = 0;
        const uint32_t count = snapshot.Counts.empty() ? ContactEventCounts[body] : snapshot.Counts[body].Contacts + snapshot.Counts[body].RemovedContacts;
        for (uint32_t i = 0; i < count; ++i) {
            ContactReport report;
            if (snapshot.Counts.empty()) {
                const ContactEvent event = ContactEvents[body * EventsPerBody + i];
                report = ReportContact(event, event.Kind == ContactRemoved ? Contact{} : Contacts[body * ContactsPerBody + live++]);
            } else if (i < snapshot.Counts[body].Contacts) report = snapshot.Contacts[body * ContactsPerBody + i];
            else report = {.Event = snapshot.RemovedContacts[body * ContactsPerBody + i - snapshot.Counts[body].Contacts]};
            const ContactEvent &event = report.Event;
            ContactChange change{
                .A = IdOf(event.BodyA),
                .B = IdOf(event.BodyB),
                .Feature = event.Feature,
                .SubShape = event.SubShape,
                .SubShapeA = event.SubShapeA,
                .Children = event.Children,
                .Kind = ContactEventKind(event.Kind),
                .Step = CompletedSteps,
                .DeltaTime = delta_time,
            };
            if (change.Kind != ContactRemoved) {
                const ContactReport &contact = report;
                change.Lambda = contact.Lambda;
                change.Approach = contact.Approach;
                change.BounceImpulse = contact.BounceImpulse;
                change.SideA = side(event.BodyA, OwnChild(event.Children), contact.PointA, contact.AnchorA);
                change.SideB = side(event.BodyB, OtherChild(event.Children), contact.PointB, contact.AnchorB);
                change.Normal = contact.Normal;
                change.Friction = contact.Friction;
                change.Restitution = contact.Restitution;
                change.NominalArea = contact.NominalArea;
                change.NominalExtent = contact.NominalExtent;
            }
            Changes.push_back(change);
        }
    }
}

Index World::AddShape(const Shape &shape) {
    const Index index = TakeSlot(FreeShapes, NumShapes, Shapes.Capacity, Overflow.Shapes);
    if (index == NoIndex) return NoIndex;
    Shapes[index] = shape;
    LiveShapes[index] = 1;
    return index;
}

Index World::AddHull(std::span<const float3> points, Pose *frame, std::optional<Pose> local) {
    const CookedHull cooked = CookHull(points);
    const uint32_t count = cooked.Vertices.size(), face_count = cooked.Faces.size();
    if (count == 0) return NoIndex;
    if (frame != nullptr) *frame = cooked.Frame;
    const Pose shape_local = local ? ComposePose(*local, cooked.Frame) : IdentityPose;

    const Index first = VertexPool.Take(count);
    const Index first_face = FacePool.Take(face_count);
    uint32_t *refused = nullptr;
    if (first == NoIndex) refused = &Overflow.ShapeVertices;
    else if (first_face == NoIndex) refused = &Overflow.HullFaces;
    const Index shape = refused != nullptr ? NoIndex : AddShape({.FirstVertex = first, .VertexCount = count, .FirstFace = first_face, .FaceCount = face_count, .Kind = ShapeHull, .Local = shape_local});
    if (shape == NoIndex) {
        VertexPool.Give(first, count);
        FacePool.Give(first_face, face_count);
        if (refused != nullptr) ++*refused;
        return NoIndex;
    }
    std::ranges::copy(cooked.Vertices, ShapeVertices.All().begin() + first);
    std::ranges::copy(cooked.Faces, HullFaces.All().begin() + first_face);
    return shape;
}

Index World::AddMesh(std::span<const float3> points, std::span<const uint32_t> indices, Pose local) {
    const CookedMesh cooked = CookMesh(points, indices);
    if (cooked.Triangles.empty()) return NoIndex;
    const uint32_t vertices = cooked.Vertices.size(), triangles = cooked.Triangles.size(), nodes = cooked.Nodes.size();

    const Index first_vertex = VertexPool.Take(vertices);
    const Index first_triangle = TrianglePool.Take(triangles);
    const Index root = NodePool.Take(nodes);
    uint32_t *refused = nullptr;
    if (first_vertex == NoIndex) refused = &Overflow.ShapeVertices;
    else if (first_triangle == NoIndex) refused = &Overflow.Triangles;
    else if (root == NoIndex) refused = &Overflow.BvhNodes;
    const Index shape = refused != nullptr ? NoIndex : AddShape({.FirstVertex = first_vertex, .VertexCount = vertices, .FirstTriangle = first_triangle, .RootNode = root, .TriangleCount = triangles, .NodeCount = nodes, .Kind = ShapeMesh, .Local = local});
    if (shape == NoIndex) {
        VertexPool.Give(first_vertex, vertices);
        TrianglePool.Give(first_triangle, triangles);
        NodePool.Give(root, nodes);
        if (refused != nullptr) ++*refused;
        return NoIndex;
    }

    std::ranges::copy(cooked.Vertices, ShapeVertices.All().begin() + first_vertex);

    for (uint32_t i = 0; i < triangles; ++i) {
        Triangle triangle = cooked.Triangles[i];
        triangle.A += first_vertex;
        triangle.B += first_vertex;
        triangle.C += first_vertex;
        Triangles[first_triangle + i] = triangle;
    }

    std::ranges::copy(cooked.Nodes, BvhNodes.All().begin() + root);
    return shape;
}

Index World::CopyShape(Shape copy) {
    if (copy.Kind == ShapeMesh) {
        std::vector<uint32_t> indices;
        for (const Triangle &triangle : Triangles.All().subspan(copy.FirstTriangle, copy.TriangleCount)) {
            indices.insert(indices.end(), {triangle.A - copy.FirstVertex, triangle.B - copy.FirstVertex, triangle.C - copy.FirstVertex});
        }
        const Index result = AddMesh(ShapeVertices.All().subspan(copy.FirstVertex, copy.VertexCount), indices, copy.Local);
        if (result != NoIndex) {
            Shapes[result].UserData = copy.UserData;
            Shapes[result].Surface = copy.Surface;
            Shapes[result].HasMaterial = copy.HasMaterial;
            Shapes[result].Mask = copy.Mask;
            Shapes[result].HasFilter = copy.HasFilter;
            Shapes[result].DoubleSided = copy.DoubleSided;
        }
        return result;
    }
    // Copies own their geometry runs so either shape can be released independently.
    if (copy.Kind == ShapeHull) {
        const Index first = VertexPool.Take(copy.VertexCount);
        const Index first_face = FacePool.Take(copy.FaceCount);
        uint32_t *refused = nullptr;
        if (first == NoIndex) refused = &Overflow.ShapeVertices;
        else if (first_face == NoIndex) refused = &Overflow.HullFaces;
        if (refused != nullptr) {
            VertexPool.Give(first, copy.VertexCount);
            FacePool.Give(first_face, copy.FaceCount);
            ++*refused;
            return NoIndex;
        }
        const auto vertices = ShapeVertices.All();
        const auto faces = HullFaces.All();
        std::ranges::copy(vertices.subspan(copy.FirstVertex, copy.VertexCount), vertices.begin() + first);
        std::ranges::copy(faces.subspan(copy.FirstFace, copy.FaceCount), faces.begin() + first_face);
        copy.FirstVertex = first;
        copy.FirstFace = first_face;
    }
    const Index shape = AddShape(copy);
    if (shape == NoIndex && copy.Kind == ShapeHull) {
        VertexPool.Give(copy.FirstVertex, copy.VertexCount);
        FacePool.Give(copy.FirstFace, copy.FaceCount);
    }
    return shape;
}

void World::ReleaseShape(Index shape) {
    const Shape held = Shapes[shape];
    if (held.Kind == ShapeHull || held.Kind == ShapeMesh) VertexPool.Give(held.FirstVertex, held.VertexCount);
    if (held.Kind == ShapeHull) FacePool.Give(held.FirstFace, held.FaceCount);
    if (held.Kind == ShapeMesh) {
        TrianglePool.Give(held.FirstTriangle, held.TriangleCount);
        NodePool.Give(held.RootNode, held.NodeCount);
    }

    if (held.Kind == ShapeCompound) {
        for (Index child : CompoundChildren.All().subspan(held.FirstVertex, held.VertexCount)) ReleaseShape(child);
        ChildPool.Give(held.FirstVertex, held.VertexCount);
    }
    LiveShapes[shape] = 0;
    FreeShapes.push_back(shape);
}

Index World::AddCompound(std::span<const Index> children, Pose *frame) {
    std::vector<Shape> leaves;
    for (Index child : children) {
        if (child >= NumShapes || !LiveShapes[child]) {
            ++RefusedCompounds;
            return NoIndex;
        }
        const Shape &shape = Shapes[child];
        if (shape.Kind == ShapeCompound) {
            for (uint32_t i = 0; i < shape.VertexCount; ++i) {
                Shape leaf = Shapes[Child(child, i)];
                leaf.Local = ComposePose(shape.Local, leaf.Local);
                if (!leaf.HasMaterial && shape.HasMaterial) leaf.Surface = shape.Surface;
                if (!leaf.HasFilter && shape.HasFilter) leaf.Mask = shape.Mask;
                leaf.HasMaterial |= shape.HasMaterial;
                leaf.HasFilter |= shape.HasFilter;
                leaves.push_back(leaf);
            }
        } else leaves.push_back(shape);
    }
    if (leaves.empty()) {
        ++RefusedCompounds;
        return NoIndex;
    }
    if (leaves.size() > CompoundChildren.Capacity) {
        ++Overflow.CompoundChildren;
        return NoIndex;
    }
    const uint32_t count = uint32_t(leaves.size());
    const Index first = ChildPool.Take(count);
    if (first == NoIndex) {
        ++Overflow.CompoundChildren;
        return NoIndex;
    }
    Shape compound{.FirstVertex = first, .VertexCount = count, .Kind = ShapeCompound};
    uint32_t made = 0;
    for (; made < count; ++made) {
        const Index copy = CopyShape(leaves[made]);
        if (copy == NoIndex) break;
        CompoundChildren[first + made] = copy;
    }
    const auto discard = [&] {
        for (uint32_t i = 0; i < made; ++i) ReleaseShape(CompoundChildren[first + i]);
        ChildPool.Give(first, count);
        TrimTail(NumShapes, FreeShapes, [this](Index at) { return LiveShapes[at] != 0; });
    };
    if (made != count) {
        discard();
        return NoIndex;
    }
    const Aggregate whole = WeighChildren(compound, ShapeVertices.All(), Shapes.All(), CompoundChildren.All());
    const bool single = count == 1 && whole.Volume > 0;
    const Pose body = single ? leaves[0].Local : (whole.Volume > 0 ? Pose{.Position = float3{float(whole.Center.x), float(whole.Center.y), float(whole.Center.z)}, .Orientation = DiagonalizeSymmetric(whole.Tensor).Orientation} : IdentityPose);
    const Pose inverse{.Position = Rotate(QuatConjugate(body.Orientation), -body.Position), .Orientation = QuatConjugate(body.Orientation)};
    std::vector<std::vector<ShapeFace>> faces;
    for (uint32_t i = 0; i < count; ++i) {
        Shape &child = Shapes[CompoundChildren[first + i]];
        child.Local = single ? IdentityPose : ComposePose(inverse, child.Local);
        if (child.Kind == ShapeBox || child.Kind == ShapeHull || child.Kind == ShapeCylinder) SetInternalFaces(child, 0);
        faces.push_back(ShapeFaces(child, child.Local, ShapeVertices.All(), HullFaces.All()));
    }
    const auto masks = BuriedFaces(faces, [](uint32_t, uint32_t) { return true; });
    for (uint32_t i = 0; i < count; ++i) {
        Shape &child = Shapes[CompoundChildren[first + i]];
        if (child.Kind == ShapeBox || child.Kind == ShapeHull || child.Kind == ShapeCylinder) SetInternalFaces(child, masks[i]);
    }
    const Index result = AddShape(compound);
    if (result == NoIndex) {
        discard();
        return NoIndex;
    }
    if (frame) *frame = body;
    return result;
}

uint32_t World::WeldStatic() {
    std::vector<Index> resting;
    std::vector<std::vector<ShapeFace>> faces;
    for (Index body = 0; body < NumBodies; ++body) {
        if (!LiveBodies[body] || Moves(Masses[body]) || Filters[body].Sensor) continue;
        const Velocity motion = Velocities[body];
        if (simd::length(motion.Linear) > 0 || simd::length(motion.Angular) > 0) continue;
        const Index shape = BodyShapes[body];
        if (shape == NoIndex) continue;
        const Shape &held = Shapes[shape];
        if (held.Kind != ShapeBox && held.Kind != ShapeHull && held.Kind != ShapeCylinder) continue;
        resting.push_back(body);
        faces.push_back(ShapeFaces(held, ComposePose(Poses[body], held.Local), ShapeVertices.All(), HullFaces.All()));
    }
    std::vector<uint32_t> wanted(NumBodies, 0);
    const auto mask = [this](Index body) { return ResolveFilter(Shapes[BodyShapes[body]], {Filters[body].Layer, Filters[body].Collides}); };
    const std::vector<uint32_t> masks = BuriedFaces(faces, [&](uint32_t i, uint32_t j) {
        return Filters[resting[i]].Scope == Filters[resting[j]].Scope && SameMask(mask(resting[i]), mask(resting[j]));
    });
    for (uint32_t i = 0; i < resting.size(); ++i) wanted[resting[i]] = masks[i];

    // Revisit all live bodies so previous welds can be undone after edits.
    uint32_t buried = 0;
    for (Index body = 0; body < NumBodies; ++body) {
        if (!LiveBodies[body]) continue;
        const uint32_t mask = wanted[body];
        Index copy = WeldedShapes[body];
        if (copy == NoIndex) {
            if (mask == 0) continue;

            copy = CopyShape(Shapes[BodyShapes[body]]);
            if (copy == NoIndex) continue;
            WeldedShapes[body] = copy;
            BodyShapes[body] = copy;
        }
        if (InternalFaces(Shapes[copy]) != mask) {
            SetInternalFaces(Shapes[copy], mask);

            Wake(body);
        }
        buried += uint32_t(std::popcount(mask));
    }
    return buried;
}

void World::DropWeld(Index body) {
    const Index copy = WeldedShapes[body];
    if (copy == NoIndex) return;
    WeldedShapes[body] = NoIndex;
    BodyShapes[body] = NoIndex;
    RemoveShape(copy);
}

Index World::AddBody(const BodyDesc &desc) {
    BodyMass mass = ShapeOrAuthoredMass(desc.Shape, desc.Density, desc.Mass);
    if (OffsetNeedsAuthoredMass(desc.Shape, mass, desc.Mass.has_value())) {
        ++OffsetsWithoutMass;
        return NoIndex;
    }
    const Index index = TakeSlot(FreeBodies, NumBodies, Poses.Capacity, Overflow.Bodies);
    if (index == NoIndex) return NoIndex;
    LiveBodies[index] = 1;

    ++Spawns[index];
    // Reset reused slots to fresh-body state so retirement cannot leak solver history.
    Colors[index] = 0;
    Incoming[index] = {};
    Poses[index] = desc.Pose;
    Velocities[index] = desc.Velocity;
    PreviousVelocities[index] = desc.Velocity;
    BodyShapes[index] = desc.Shape;
    Quiet[index] = 0;
    RestPoses[index] = desc.Pose;
    Materials[index] = desc.Surface.value_or(Material{desc.Friction, desc.Friction, desc.Restitution, CombineGeometricMean, CombineMaximum});
    Filters[index] = {.Layer = desc.Layer, .Collides = desc.CollidesWith, .Sensor = desc.Sensor, .GeometryActive = desc.GeometryActive, .Scope = desc.Scope};
    if (index + 1 == NumBodies) {
        Excluded[index + 1] = Excluded[index];
        JointIncidence[index + 1] = JointIncidence[index];
    }

    mass.GravityScale = desc.GravityScale;
    mass.LinearDamping = desc.LinearDamping;
    mass.AngularDamping = desc.AngularDamping;
    Masses[index] = mass;
    return index;
}

namespace {

uint32_t Modes(const JointAxisMode (&axes)[3]) {
    return uint32_t(axes[0]) | (uint32_t(axes[1]) << 3) | (uint32_t(axes[2]) << 6);
}

std::optional<Joint> MakeJoint(const JointDesc &desc, Pose a, Pose b) {
    for (uint32_t row = 0; row < 6; ++row) {
        const uint32_t axis = row % 3;
        const auto *modes = row < 3 ? desc.Linear : desc.Angular;
        const uint32_t mask = row < 3 ? desc.LinearLimitAxes[axis] : desc.AngularLimitAxes[axis];
        if (!mask) continue;
        if (mask > 7 || uint32_t(std::countr_zero(mask)) != axis || modes[axis] != AxisLimited) return {};
        for (uint32_t other = axis + 1; other < 3; ++other)
            if ((mask & (1u << other)) && modes[other] != AxisFree) return {};
    }
    const float3 at_a = desc.AtA.value_or(desc.At), at_b = desc.AtB.value_or(desc.At);
    const float4 frame = desc.Frame.value_or(b.Orientation);
    Joint joint{
        .AnchorA = LocalPoint(a, at_a),
        .AnchorB = LocalPoint(b, at_b),
        .FrameA = QuatMul(QuatConjugate(a.Orientation), desc.FrameA.value_or(frame)),
        .FrameB = QuatMul(QuatConjugate(b.Orientation), desc.FrameB.value_or(frame)),
        .MotorSpeed = desc.MotorSpeed,
        .MotorTarget = desc.MotorTarget,
        .MotorMaxTorque = desc.MotorMaxTorque,
        .LimitLow = desc.LimitLow,
        .LimitHigh = desc.LimitHigh,
        .LinearMotorSpeed = desc.LinearMotorSpeed,
        .LinearMotorTarget = desc.LinearMotorTarget,
        .LinearMotorMaxForce = desc.LinearMotorMaxForce,
        .LinearLimitLow = desc.LinearLimitLow,
        .LinearLimitHigh = desc.LinearLimitHigh,
        .LinearStiffness = desc.LinearStiffness,
        .AngularStiffness = desc.AngularStiffness,
        .LinearDamping = desc.LinearDamping,
        .AngularDamping = desc.AngularDamping,
        .BodyA = desc.BodyA,
        .BodyB = desc.BodyB,
        .LinearModes = Modes(desc.Linear),
        .AngularModes = Modes(desc.Angular),
        .Active = 1,
        .Suppresses = desc.Collide ? 0u : 1u,
        .BreakForce = desc.BreakForce,
        .BreakTorque = desc.BreakTorque,
    };
    std::ranges::copy(desc.Drives, joint.Drives);
    std::ranges::copy(desc.LinearLimitAxes, joint.LinearLimitAxes);
    std::ranges::copy(desc.AngularLimitAxes, joint.AngularLimitAxes);
    ResetJoint(joint);
    return joint;
}
} // namespace

Index World::AddJoint(const JointDesc &desc) {
    if (!Alive(desc.BodyA) || !Alive(desc.BodyB)) return NoIndex;
    const auto joint = MakeJoint(desc, Poses[desc.BodyA], Poses[desc.BodyB]);
    if (!joint) return NoIndex;
    const Index index = TakeSlot(FreeJoints, NumJoints, Joints.Capacity, Overflow.Joints);
    if (index == NoIndex) return NoIndex;
    Joints[index] = *joint;
    LiveJoints[index] = 1;
    EngageJoint(index);
    RebuildExcluded();
    return index;
}

bool World::SetJoint(Index index, const JointDesc &desc) {
    if (index >= NumJoints || !LiveJoints[index] || !Alive(desc.BodyA) || !Alive(desc.BodyB)) return false;
    auto joint = MakeJoint(desc, Poses[desc.BodyA], Poses[desc.BodyB]);
    if (!joint) return false;
    auto &current = Joints[index];
    const bool topology_changed = current.BodyA != desc.BodyA || current.BodyB != desc.BodyB || current.Suppresses != joint->Suppresses;
    const uint32_t was_active = current.Active;
    Quiet[current.BodyA] = Quiet[current.BodyB] = Quiet[desc.BodyA] = Quiet[desc.BodyB] = 0;
    joint->Broken = current.Broken;
    std::ranges::copy(current.Exclusions, joint->Exclusions);
    current = *joint;
    EngageJoint(index);
    if (topology_changed || current.Active != was_active) RebuildExcluded();
    return true;
}

bool World::SetBodyScope(Index body, uint64_t scope) {
    if (!Alive(body)) return false;
    if (Filters[body].Scope == scope) return true;
    Filters[body].Scope = scope;
    Wake(body);
    bool changed = false;
    for (Index joint = 0; joint < NumJoints; ++joint) {
        const Joint &held = Joints[joint];
        if (LiveJoints[joint] && (held.BodyA == body || held.BodyB == body)) changed |= EngageJoint(joint);
    }
    if (changed) RebuildExcluded();
    return true;
}

// A joint is active while it is unbroken and its bodies share a scope, and a change of engagement discards its solver history.
bool World::EngageJoint(Index index) {
    Joint &joint = Joints[index];
    const uint32_t active = !joint.Broken && SharesScope(Filters[joint.BodyA], Filters[joint.BodyB]) ? 1u : 0u;
    if (joint.Active == active) return false;
    joint.Active = active;
    ResetJoint(joint);
    Quiet[joint.BodyA] = Quiet[joint.BodyB] = 0;
    return true;
}

void World::RebuildExcluded() {
    TrimTail(NumJoints, FreeJoints, [this](Index at) { return LiveJoints[at] != 0; });
    // Lays out each body's entries after the body offsets, calling `entries` once to count them and once to write them.
    // Adding an entry returns its first word while writing, and NoIndex while counting.
    const auto layout = [this](mtl::Buffer<Index> &links, auto &&entries) {
        std::vector<Index> cursor(NumBodies, 0);
        entries([&](Index body, auto... entry) {
            cursor[body] += sizeof...(entry);
            return NoIndex;
        });
        Index end = Poses.Capacity + 1;
        for (Index body = 0; body < NumBodies; ++body) {
            links[body] = end;
            end += std::exchange(cursor[body], links[body]);
        }
        links[NumBodies] = end;
        entries([&](Index body, auto... entry) {
            const Index first = cursor[body];
            ((links[cursor[body]++] = entry), ...);
            return first;
        });
    };
    // Each body's joints.
    layout(JointIncidence, [this](auto &&add) {
        for (Index i = 0; i < NumJoints; ++i) {
            if (!Joints[i].Active) continue;
            add(Joints[i].BodyA, i);
            add(Joints[i].BodyB, i);
        }
    });
    // Each body's exclusions as `ExcludesLeaves` reads them: the partner, the body's leaf and the partner's leaf.
    // Each collision-suppressing joint holds the words of its own two entries, which its break clears.
    layout(Excluded, [this](auto &&add) {
        const auto exclude = [&](ExclusionSide a, ExclusionSide b) {
            return std::array{add(a.Body, b.Body, a.Leaf, b.Leaf), add(b.Body, a.Body, b.Leaf, a.Leaf)};
        };
        for (auto &joint : Joints.All().first(NumJoints)) std::ranges::copy(joint.Active && joint.Suppresses ? exclude({joint.BodyA}, {joint.BodyB}) : std::array{NoIndex, NoIndex}, joint.Exclusions);
        for (const auto [a, b] : Pairs) exclude(a, b);
    });
}

bool World::SetExcludedPairs(std::span<const ExcludedPair> pairs) {
    std::vector<ExcludedPair> next;
    next.reserve(pairs.size());
    for (const auto [a, b] : pairs) {
        if (a.Body == b.Body || !Alive(a.Body) || !Alive(b.Body)) return false;
        next.push_back(b < a ? ExcludedPair{b, a} : ExcludedPair{a, b});
    }
    std::ranges::sort(next);
    next.erase(std::ranges::unique(next).begin(), next.end());
    if (next.size() > PairLimit) {
        ++Overflow.ExcludedPairs;
        return false;
    }
    if (next == Pairs) return true;
    std::vector<ExcludedPair> changed;
    std::ranges::set_symmetric_difference(Pairs, next, std::back_inserter(changed));
    Pairs = std::move(next);
    RebuildExcluded();
    for (const auto [a, b] : changed) {
        Wake(a.Body);
        Wake(b.Body);
    }
    return true;
}

bool World::RemoveBody(Index body) {
    if (!Alive(body)) return false;
    RemoveBodies({&body, 1});
    return true;
}

void World::RemoveBodies(std::span<const Index> bodies) {
    std::vector<uint8_t> removed(NumBodies, 0);
    std::vector<Index> live;
    live.reserve(bodies.size());
    for (const Index body : bodies) {
        if (!Alive(body) || removed[body]) continue;
        removed[body] = 1;
        live.push_back(body);
        // Wake before clearing the contact runs it traverses.
        Wake(body);
    }
    if (live.empty()) return;

    bool removed_joints = false;
    for (Index joint = 0; joint < NumJoints; ++joint) {
        const Joint &held = Joints[joint];
        if (LiveJoints[joint] && (removed[held.BodyA] || removed[held.BodyB])) removed_joints |= RetireJoint(joint);
    }
    if (std::erase_if(Pairs, [&](const auto &pair) { return removed[pair[0].Body] || removed[pair[1].Body]; }) > 0 || removed_joints) RebuildExcluded();
    EndContacts(removed, live);
    for (const Index body : live) {
        DropWeld(body);
        BodyShapes[body] = NoIndex;
        Masses[body] = StaticMass;
        Velocities[body] = {};
        LiveBodies[body] = 0;
        RetiredBodies.push_back(body);
    }
}

bool World::RetireJoint(Index joint) {
    if (joint >= NumJoints || !LiveJoints[joint]) return false;
    const Joint &held = Joints[joint];

    Quiet[held.BodyA] = 0;
    Quiet[held.BodyB] = 0;
    Joints[joint].Active = 0;
    LiveJoints[joint] = 0;
    FreeJoints.push_back(joint);
    return true;
}

bool World::RemoveJoint(Index joint) {
    if (!RetireJoint(joint)) return false;
    RebuildExcluded();
    return true;
}

bool World::RemoveShape(Index shape) {
    if (shape >= NumShapes || !LiveShapes[shape]) return false;
    RemoveShapes({&shape, 1});
    return !LiveShapes[shape];
}

void World::RemoveShapes(std::span<const Index> shapes) {
    std::vector<uint8_t> marked(NumShapes, 0);
    bool any = false;
    for (const Index shape : shapes) {
        if (shape >= NumShapes || !LiveShapes[shape]) continue;
        marked[shape] = 1;
        any = true;
    }
    if (!any) return;
    // A shape a body or another compound holds stays.
    for (Index body = 0; body < NumBodies; ++body)
        if (LiveBodies[body] && BodyShapes[body] < NumShapes) marked[BodyShapes[body]] = 0;
    for (Index other = 0; other < NumShapes; ++other) {
        if (!LiveShapes[other] || Shapes[other].Kind != ShapeCompound) continue;
        const Shape parent = Shapes[other];
        for (uint32_t i = 0; i < parent.VertexCount; ++i) {
            const Index child = ChildOf(parent, i, CompoundChildren.All().data());
            if (child == NoIndex) break;
            if (child < NumShapes) marked[child] = 0;
        }
    }
    for (const Index shape : shapes) {
        if (shape >= NumShapes || !marked[shape] || !LiveShapes[shape]) continue;
        marked[shape] = 0;
        ReleaseShape(shape);
    }
    TrimTail(NumShapes, FreeShapes, [this](Index at) { return LiveShapes[at] != 0; });
}

bool World::SetBodyShape(Index body, Index shape, float density, std::optional<AuthoredMass> authored) {
    if (!Alive(body)) return false;
    if (shape != NoIndex && (shape >= NumShapes || !LiveShapes[shape])) return false;

    BodyMass mass = ShapeOrAuthoredMass(shape, density, authored);
    if (OffsetNeedsAuthoredMass(shape, mass, authored.has_value())) {
        ++OffsetsWithoutMass;
        return false;
    }
    Wake(body);
    std::vector<uint8_t> removed(NumBodies, 0);
    removed[body] = 1;
    EndContacts(removed, {&body, 1});

    if (shape != WeldedShapes[body]) DropWeld(body);
    BodyShapes[body] = shape;
    const BodyMass held = Masses[body];
    mass.GravityScale = held.GravityScale;
    mass.LinearDamping = held.LinearDamping;
    mass.AngularDamping = held.AngularDamping;
    Masses[body] = mass;
    return true;
}

bool World::SetBodyMass(Index body, const BodyMass &mass) {
    if (!Alive(body)) return false;
    Masses[body] = mass;
    // A moving body sheds the welded copy it held while resting.
    if (Moves(mass)) DropWeld(body);
    Wake(body);
    return true;
}

bool World::SetGeometryActive(Index body, bool active) {
    if (!Alive(body)) return false;
    Filters[body].GeometryActive = active;
    return true;
}

bool World::SetMeshVertices(Index index, std::span<const float3> points) {
    if (index >= NumShapes || !LiveShapes[index]) return false;
    const Shape &shape = Shapes[index];
    if (shape.Kind != ShapeMesh || points.size() != shape.VertexCount ||
        uint64_t(shape.FirstVertex) + shape.VertexCount > ShapeVertices.Capacity ||
        uint64_t(shape.FirstTriangle) + shape.TriangleCount > Triangles.Capacity ||
        uint64_t(shape.RootNode) + shape.NodeCount > BvhNodes.Capacity) return false;
    // Validate/refit scratch before touching shared buffers. Input may alias the
    // current vertices, and refit uses mesh-local indices without recooking.
    std::vector<float3> vertices(points.begin(), points.end());
    const auto current_triangles = Triangles.All().subspan(shape.FirstTriangle, shape.TriangleCount);
    const auto current_nodes = BvhNodes.All().subspan(shape.RootNode, shape.NodeCount);
    std::vector<Triangle> triangles(current_triangles.begin(), current_triangles.end());
    std::vector<BvhNode> nodes(current_nodes.begin(), current_nodes.end());
    for (auto &triangle : triangles) {
        for (Index *vertex : {&triangle.A, &triangle.B, &triangle.C}) {
            if (*vertex < shape.FirstVertex || *vertex - shape.FirstVertex >= shape.VertexCount) return false;
            *vertex -= shape.FirstVertex;
        }
    }
    if (!RefitMesh(vertices, triangles, nodes)) return false;
    for (auto &triangle : triangles) {
        triangle.A += shape.FirstVertex;
        triangle.B += shape.FirstVertex;
        triangle.C += shape.FirstVertex;
    }
    std::ranges::copy(vertices, ShapeVertices.All().begin() + shape.FirstVertex);
    std::ranges::copy(triangles, current_triangles.begin());
    std::ranges::copy(nodes, current_nodes.begin());
    for (Index body = 0; body < NumBodies; ++body)
        if (Alive(body)) {
            const Index held = BodyShapes[body];
            bool affected = held == index;
            if (held < NumShapes && Shapes[held].Kind == ShapeCompound)
                for (uint32_t child = 0; child < Shapes[held].VertexCount; ++child) affected |= Child(held, child) == index;
            if (affected) Wake(body);
        }
    return true;
}

void World::OnStepped(float delta_time, const StepSnapshot &snapshot) {
    ++CompletedSteps;
    UpdateSensorOverlaps(snapshot);

    DrainContactEvents(delta_time, snapshot);
    // Delay body-slot reuse until completed reporting no longer refers to its previous occupant.
    ReclaimBodies();
}

std::vector<SweptTrianglePair> World::CollectSweptTriangles(std::span<const SweptMesh> input, double margin, uint32_t capacity) const {
    if (!std::isfinite(margin) || margin < 0 || !capacity)
        throw std::invalid_argument("Invalid swept geometry margin or capacity");
    struct Mesh {
        const SweptMesh *Input;
        const Shape *Asset;
        CollisionMask Mask;
        std::vector<SweptBounds> Triangles, Nodes;
    };
    const auto merge = [](SweptBounds a, const SweptBounds &b) {
        for (int k = 0; k < 3; ++k) {
            a.Low[k] = std::min(a.Low[k], b.Low[k]);
            a.High[k] = std::max(a.High[k], b.High[k]);
        }
        return a;
    };
    const auto overlaps = [margin](const SweptBounds &a, const SweptBounds &b) {
        // Outward round the comparison threshold, including zero-margin ties.
        for (int k = 0; k < 3; ++k)
            if (a.Low[k] > std::nextafter(b.High[k] + margin, INFINITY) ||
                b.Low[k] > std::nextafter(a.High[k] + margin, INFINITY)) return false;
        return true;
    };
    // A fixed separating direction certifies clearance even if the actual
    // triangle normals vary during the interval. Centers only propose axes;
    // rejection always projects the complete caller-supplied vertex boxes.
    const auto separated_triangles = [&](const Mesh &a, uint32_t ta, const Mesh &b, uint32_t tb) {
        using D3 = std::array<double, 3>;
        std::array<SweptBounds, 3> av, bv;
        std::array<D3, 3> ac, bc, ae, be;
        const auto gather = [&](const Mesh &m, uint32_t t, auto &bounds, auto &centers) {
            const auto &triangle = Triangles[m.Asset->FirstTriangle + t];
            const Index corners[]{triangle.A, triangle.B, triangle.C};
            for (int i = 0; i < 3; ++i) {
                bounds[i] = m.Input->Vertices[corners[i] - m.Asset->FirstVertex];
                for (int k = 0; k < 3; ++k) centers[i][k] = std::midpoint(bounds[i].Low[k], bounds[i].High[k]);
            }
        };
        gather(a, ta, av, ac);
        gather(b, tb, bv, bc);
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) {
                ae[i][k] = ac[(i + 1) % 3][k] - ac[i][k];
                be[i][k] = bc[(i + 1) % 3][k] - bc[i][k];
            }
        const auto cross = [](D3 x, D3 y) -> D3 {
            return {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
        };
        const auto separated = [&](D3 axis) {
            double maximum = 0;
            for (double x : axis) {
                if (!std::isfinite(x)) return false;
                maximum = std::max(maximum, std::abs(x));
            }
            if (!(maximum > 0)) return false;
            for (double &x : axis) x /= maximum;
            const double norm = std::hypot(axis[0], axis[1], axis[2]);
            const auto project = [&](const auto &vertices) {
                std::array<double, 2> range{INFINITY, -INFINITY};
                for (const auto &v : vertices) {
                    double low = 0, high = 0, magnitude = 0;
                    for (int k = 0; k < 3; ++k) {
                        const double x = axis[k] * v.Low[k], y = axis[k] * v.High[k];
                        low += std::min(x, y);
                        high += std::max(x, y);
                        magnitude += std::max(std::abs(x), std::abs(y));
                    }
                    const double error = 32 * std::numeric_limits<double>::epsilon() * magnitude +
                        16 * std::numeric_limits<double>::denorm_min();
                    if (!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(error))
                        return std::array<double, 2>{-INFINITY, INFINITY};
                    range[0] = std::min(range[0], std::nextafter(low - error, -INFINITY));
                    range[1] = std::max(range[1], std::nextafter(high + error, INFINITY));
                }
                return range;
            };
            const auto pa = project(av), pb = project(bv);
            const double reach = std::nextafter(margin * norm * (1 + 8 * std::numeric_limits<double>::epsilon()), INFINITY);
            return pa[0] > std::nextafter(pb[1] + reach, INFINITY) || pb[0] > std::nextafter(pa[1] + reach, INFINITY);
        };
        const D3 an = cross(ae[0], ae[1]), bn = cross(be[0], be[1]);
        if (separated(an) || separated(bn)) return true;
        for (int i = 0; i < 3; ++i) {
            if (separated(cross(an, ae[i])) || separated(cross(an, be[i])) ||
                separated(cross(bn, ae[i])) || separated(cross(bn, be[i]))) return true;
            for (int j = 0; j < 3; ++j)
                if (separated(cross(ae[i], be[j]))) return true;
        }
        return false;
    };
    std::vector<Mesh> meshes;
    std::vector<bool> used(input.size());
    for (Index body = 0; body < BodyCount(); ++body) {
        if (!Alive(body) || Filters[body].Sensor) continue;
        const Index root_index = BodyShapes[body];
        if (root_index == NoIndex) continue;
        if (root_index >= ShapeCount()) throw std::invalid_argument("Invalid swept body shape");
        const Shape &root = Shapes[root_index];
        const CollisionMask inherited = ResolveFilter(root, {Filters[body].Layer, Filters[body].Collides});
        const uint32_t leaves = root.Kind == ShapeCompound ? root.VertexCount : 1;
        for (uint32_t leaf = 0; leaf < leaves; ++leaf) {
            const uint32_t child = root.Kind == ShapeCompound ? leaf : NoIndex;
            const Index shape_index = child == NoIndex ? root_index : Child(root_index, leaf);
            if (shape_index >= ShapeCount()) throw std::invalid_argument("Invalid swept mesh leaf");
            const Shape &shape = Shapes[shape_index];
            if (shape.Kind != ShapeMesh) throw std::invalid_argument("Swept geometry supports mesh leaves only");
            std::size_t found = input.size();
            for (std::size_t i = 0; i < input.size(); ++i)
                if (input[i].Body == IdOf(body) && input[i].Shape == shape_index && input[i].Child == child) {
                    if (found != input.size()) throw std::invalid_argument("Duplicate swept mesh leaf");
                    found = i;
                }
            if (found == input.size()) throw std::invalid_argument("Missing swept mesh leaf or stale body generation");
            used[found] = true;
            const auto &request = input[found];
            if (!shape.VertexCount || !shape.TriangleCount || !shape.NodeCount ||
                request.Vertices.size() != shape.VertexCount ||
                uint64_t(shape.FirstVertex) + shape.VertexCount > ShapeVertices.Capacity ||
                uint64_t(shape.FirstTriangle) + shape.TriangleCount > Triangles.Capacity ||
                uint64_t(shape.RootNode) + shape.NodeCount > BvhNodes.Capacity)
                throw std::invalid_argument("Invalid swept mesh storage ranges");
            for (const auto &bound : request.Vertices)
                for (int k = 0; k < 3; ++k)
                    if (!std::isfinite(bound.Low[k]) || !std::isfinite(bound.High[k]) || bound.Low[k] > bound.High[k])
                        throw std::invalid_argument("Invalid swept vertex bounds");
            Mesh mesh{&request, &shape, ResolveFilter(shape, inherited), {}, {}};
            mesh.Triangles.resize(shape.TriangleCount);
            mesh.Nodes.resize(shape.NodeCount);
            for (uint32_t t = 0; t < shape.TriangleCount; ++t) {
                const auto &triangle = Triangles[shape.FirstTriangle + t];
                bool first = true;
                for (Index corner : {triangle.A, triangle.B, triangle.C}) {
                    if (corner < shape.FirstVertex || uint64_t(corner) - shape.FirstVertex >= shape.VertexCount)
                        throw std::invalid_argument("Invalid swept mesh triangle");
                    const auto &bound = request.Vertices[corner - shape.FirstVertex];
                    mesh.Triangles[t] = first ? bound : merge(mesh.Triangles[t], bound);
                    first = false;
                }
            }
            std::vector<uint8_t> covered(shape.TriangleCount);
            const auto visit = [&](auto &&self, uint32_t node, uint32_t depth) -> uint64_t {
                if (node >= shape.NodeCount || depth >= 32) throw std::invalid_argument("Invalid swept mesh BVH topology");
                const auto &n = BvhNodes[shape.RootNode + node];
                if (n.Count) {
                    if (n.Count > 4 || uint64_t(n.First) + n.Count > shape.TriangleCount)
                        throw std::invalid_argument("Invalid swept mesh BVH leaf");
                    for (uint32_t t = n.First; t < n.First + n.Count; ++t) {
                        if (covered[t]++) throw std::invalid_argument("Repeated swept mesh BVH triangle");
                        mesh.Nodes[node] = t == n.First ? mesh.Triangles[t] : merge(mesh.Nodes[node], mesh.Triangles[t]);
                    }
                    return uint64_t(node) + 1;
                }
                if (n.First <= uint64_t(node) + 1 || n.First >= shape.NodeCount || self(self, node + 1, depth + 1) != n.First)
                    throw std::invalid_argument("Invalid swept mesh BVH branch");
                const uint64_t end = self(self, n.First, depth + 1);
                mesh.Nodes[node] = merge(mesh.Nodes[node + 1], mesh.Nodes[n.First]);
                return end;
            };
            if (visit(visit, 0, 0) != shape.NodeCount || !std::ranges::all_of(covered, [](uint8_t x) { return x == 1; }))
                throw std::invalid_argument("Incomplete swept mesh BVH");
            meshes.push_back(std::move(mesh));
        }
    }
    if (!std::ranges::all_of(used, [](bool x) { return x; })) throw std::invalid_argument("Unknown or excluded swept mesh registration");
    std::vector<SweptTrianglePair> result;
    for (std::size_t a = 0; a < meshes.size(); ++a)
        for (std::size_t b = a + 1; b < meshes.size(); ++b) {
            const auto &ma = meshes[a], &mb = meshes[b];
            const Index ia = ma.Input->Body.Slot, ib = mb.Input->Body.Slot;
            if (ia == ib || !SharesScope(Filters[ia], Filters[ib]) || !Allows(ma.Mask, mb.Mask) ||
                (!(Moves(Masses[ia]) || Filters[ia].GeometryActive) && !(Moves(Masses[ib]) || Filters[ib].GeometryActive))) continue;
            if (ExcludesLeaves(Excluded.All(), ia, ma.Input->Child == NoIndex ? 0 : ma.Input->Child, ib, mb.Input->Child == NoIndex ? 0 : mb.Input->Child)) continue;
            const auto walk = [&](auto &&self, uint32_t na, uint32_t nb) -> void {
                if (!overlaps(ma.Nodes[na], mb.Nodes[nb])) return;
                const auto &an = BvhNodes[ma.Asset->RootNode + na], &bn = BvhNodes[mb.Asset->RootNode + nb];
                if (an.Count && bn.Count) {
                    for (uint32_t ta = an.First; ta < an.First + an.Count; ++ta)
                        for (uint32_t tb = bn.First; tb < bn.First + bn.Count; ++tb)
                            if (overlaps(ma.Triangles[ta], mb.Triangles[tb]) && !separated_triangles(ma, ta, mb, tb)) {
                                if (result.size() == capacity) throw std::overflow_error("Swept triangle pair capacity exceeded");
                                result.push_back({ma.Input->Body, mb.Input->Body, ma.Input->Shape, mb.Input->Shape, ma.Input->Child, mb.Input->Child, ma.Asset->FirstTriangle + ta, mb.Asset->FirstTriangle + tb});
                            }
                } else if (!an.Count) {
                    self(self, na + 1, nb);
                    self(self, an.First, nb);
                } else {
                    self(self, na, nb + 1);
                    self(self, na, bn.First);
                }
            };
            walk(walk, 0, 0);
        }
    return result;
}

} // namespace rbp
