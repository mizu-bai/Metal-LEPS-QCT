#pragma once

#include <metal_stdlib>

using namespace metal;

// Unit System
// - distance: Angstrom
// - force: kJ/mol/Angstrom
// - time: fs
// - mass: amu
static constexpr constant float kUnitFactor = 1.0e-04f;

// Pairwise separation beyond which a trajectory outcome is sealed: the
// potential's pair forces fall off as exp(-alpha * r) and are negligible
// there, so the fragments only coast and can no longer react. Sealing
// recognizes both three-body dissociation (every pair far apart and
// receding) and atom + bound-diatom asymptotic channels (a spectator far
// from and receding from a pair whose Morse internal energy is negative).
static constexpr constant float kSealedDistance = 10.0f;  // Angstrom

template <unsigned int N> struct PhaseSpace {
    float3 positions[N];
    float3 momenta[N];
    float3 positionCorrections[N]; // Kahan Summation
};

// a trajectory is sealed when its outcome can no longer change: either all
// pairs are farther apart than kSealedDistance and moving apart (three-body
// dissociation), or one atom is receding from the center of mass of a
// genuinely bound diatom that stays closer than kSealedDistance (asymptotic
// atom + diatom channel). The bound-pair test uses the Morse internal energy
// so a close but unbound pair never seals the trajectory prematurely.
template <unsigned int N, typename PotentialType>
inline bool trajectoryIsSealed(const thread PhaseSpace<N>& space, constant float* masses,
                               const thread PotentialType& potential) {
    // three-body dissociation: every pair far apart and receding
    bool dissociated = true;

    for (unsigned int i = 0; i < N; ++i) {
        for (unsigned int j = i + 1; j < N; ++j) {
            float3 dr = space.positions[i] - space.positions[j];

            if (length(dr) <= kSealedDistance) {
                dissociated = false;
                break;
            }

            float3 dv = space.momenta[i] / masses[i] - space.momenta[j] / masses[j];

            if (dot(dr, dv) <= 0.0f) {
                dissociated = false;
                break;
            }
        }

        if (!dissociated) {
            break;
        }
    }

    if (dissociated) {
        return true;
    }

    // bound atom + diatom asymptotic channel
    if (N == 3) {
        for (unsigned int k = 0; k < 3; ++k) {
            unsigned int i = (k + 1) % 3;
            unsigned int j = (k + 2) % 3;

            float3 drKi = space.positions[k] - space.positions[i];
            float3 drKj = space.positions[k] - space.positions[j];

            if (length(drKi) <= kSealedDistance || length(drKj) <= kSealedDistance) {
                continue;
            }

            float3 drIJ = space.positions[i] - space.positions[j];
            float rIJ = length(drIJ);

            if (rIJ >= kSealedDistance) {
                continue;
            }

            float mi = masses[i];
            float mj = masses[j];

            float3 rCM = (mi * space.positions[i] + mj * space.positions[j]) / (mi + mj);
            float3 vCM = (space.momenta[i] + space.momenta[j]) / (mi + mj);
            float3 vK = space.momenta[k] / masses[k];

            // spectator must recede from the diatom center of mass
            if (dot(space.positions[k] - rCM, vK - vCM) <= 0.0f) {
                continue;
            }

            // the partner pair must be genuinely bound: internal energy
            // (relative kinetic + Morse) negative, all in kJ/mol
            float3 dvIJ = space.momenta[i] / mi - space.momenta[j] / mj;
            float muIJ = mi * mj / (mi + mj);
            float internalEnergy = 0.5f * muIJ * length_squared(dvIJ) / kUnitFactor
                                   + potential.calculateDiatomicEnergy(rIJ);

            if (internalEnergy < 0.0f) {
                return true;
            }
        }
    }

    return false;
}

template <typename PotentialType>
inline void
performVelocityVerletIntegration(device float3* globalPositions, device float3* globalMomenta,
                                 constant typename PotentialType::Parameters& parameters,
                                 constant float* masses, float timeStep, uint totalSteps,
                                 uint index) {
    constexpr unsigned int N = PotentialType::atomCount;
    uint offset = index * N;

    PhaseSpace<N> phaseSpace;
    float3 forces[N];
    float energy = 0.0f;

    for (unsigned int i = 0; i < N; ++i) {
        phaseSpace.positions[i] = globalPositions[offset + i];
        phaseSpace.momenta[i] = globalMomenta[offset + i];
        phaseSpace.positionCorrections[i] = float3(0.0f);
    }

    PotentialType potential = {parameters};

    potential.calculateEnergyAndForces(phaseSpace.positions, &energy, forces, 0);

    for (uint step = 0; step < totalSteps; ++step) {
        if (trajectoryIsSealed(phaseSpace, masses, potential)) {
            break;
        }

        // 1. positions update
        for (unsigned int i = 0; i < N; ++i) {
            float m = masses[i];

            // v = p / m
            float3 velocity = phaseSpace.momenta[i] / m;

            // a = F / m
            float3 acceleration = forces[i] / m * kUnitFactor;

            // x(t + dt) = x(t) + v * dt + 0.5 * a * dt^2
            float3 dx = velocity * timeStep + 0.5f * acceleration * timeStep * timeStep;
            float3 y = dx - phaseSpace.positionCorrections[i];
            float3 temp = phaseSpace.positions[i] + y;

            phaseSpace.positionCorrections[i] = (temp - phaseSpace.positions[i]) - y;
            phaseSpace.positions[i] = temp;
        }

        // 2. momenta update half
        for (unsigned int i = 0; i < N; ++i) {
            // p(t + dt / 2) = p(t) + 0.5 * F * dt
            phaseSpace.momenta[i] += 0.5f * forces[i] * timeStep * kUnitFactor;
        }

        // 3. new force
        float3 forcesNew[N];
        potential.calculateEnergyAndForces(phaseSpace.positions, &energy, forcesNew, 0);

        // 4. momenta update last
        for (unsigned int i = 0; i < N; ++i) {
            // p(t + dt) = p(t + dt / 2) + 0.5 * F_new * dt
            phaseSpace.momenta[i] += 0.5f * forcesNew[i] * timeStep * kUnitFactor;

            forces[i] = forcesNew[i];
        }
    }

    for (unsigned int i = 0; i < N; ++i) {
        globalPositions[offset + i] = phaseSpace.positions[i];
        globalMomenta[offset + i] = phaseSpace.momenta[i];
    }
}
