"""
Target models.

Each target is made of SCATTERERS (reflecting elements):
  - Body points    : move together with the target (bulk motion -> body Doppler)
  - Moving parts   : rotor blades, propellers, engine blades, wings. These add
                     extra periodic motion on top of the body -> MICRO-DOPPLER,
                     the target's "fingerprint".

Blades and wings are modelled as continuous LINE scatterers (the standard
V.C. Chen micro-Doppler blade model), not as a few separate points. For a straight
blade whose projection on the line of sight is u(t), the echo integrated along the blade is

    amplitude(t) = sqrt(rcs) * sinc(2 * u(t) * L / wavelength)
    range(t)     = hub + u(t) * (blade centre radius)

The sinc is ~1 only when the blade is perpendicular to the radar (u ~ 0): this is the
"BLADE FLASH". At other angles the echo is weak, but the blade tips still produce
sinusoidal Doppler traces.

For every pulse time t, a target returns:
  ranges     (n_pulses, n_scatterers) : distance of each scatterer from the radar [m]
  amplitudes (n_pulses, n_scatterers) : reflection amplitude of each scatterer

Geometry (simplified):
  - The radar looks along the line of sight (LOS).
  - aspect    : angle between the LOS and the target's nose (0 = nose-on, coming at us)
  - elevation : angle of the LOS above the target's horizontal plane
  Only motion ALONG the LOS changes range, so every moving part is projected onto the LOS.

The parameter ranges in each random() method are generic, public, approximate values,
not real signatures of any specific aircraft.

To add a new target: write a class like the ones below and add it to TARGET_CLASSES.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

# Each element: (range offsets (n_pulses, n) [m], amplitudes (n_pulses, n))
Part = tuple[np.ndarray, np.ndarray]


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------

def body_points(t: np.ndarray, length: float, rcs: float, aspect: float, n_points: int = 5) -> Part:
    """Rigid body: points spread along the fuselage, projected onto the LOS."""
    x = np.linspace(-length / 2, length / 2, n_points) * np.cos(aspect)
    offsets = np.broadcast_to(x, (len(t), n_points))
    amps = np.full((len(t), n_points), np.sqrt(rcs) / n_points)
    return offsets, amps


def line_scatterer(u: np.ndarray, r1: float, r2: float, rcs: float, wavelength: float,
                   hub_offset: float = 0.0) -> Part:
    """
    Straight line (blade/wing) from radius r1 to r2, whose direction projected on the LOS is u(t).
    The echo integrated along the line equals one equivalent point at the line centre,
    with amplitude sqrt(rcs) * sinc(2 u L / wavelength).
    """
    length, centre = r2 - r1, (r1 + r2) / 2
    offsets = hub_offset + u * centre
    amps = np.sqrt(rcs) * np.sinc(2 * u * length / wavelength)
    return offsets, amps


def rotor_blades(
    t: np.ndarray,
    wavelength: float,
    n_blades: int,
    radius: float,
    rot_rate: float,
    projection: float,
    blade_rcs: float,
    hub_offset: float = 0.0,
    phase0: float = 0.0,
    root_ratio: float = 0.1,
) -> Part:
    """
    Rotating blades (helicopter rotor, drone propeller, jet engine fan).

    rot_rate   : revolutions per second (negative = opposite direction)
    projection : 0..1, how much of the rotation plane is seen along the LOS
    """
    blade_angles = phase0 + 2 * np.pi * np.arange(n_blades) / n_blades     # (B,)
    u = projection * np.cos(2 * np.pi * rot_rate * t[:, None] + blade_angles[None, :])  # (T,B)
    return line_scatterer(u, root_ratio * radius, radius, blade_rcs, wavelength, hub_offset)


def flapping_wing(
    t: np.ndarray,
    wavelength: float,
    wing_length: float,
    flap_freq: float,
    flap_amp: float,
    aspect: float,
    elevation: float,
    side: int,
    wing_rcs: float,
    phase0: float = 0.0,
) -> Part:
    """
    One flapping wing (bird). The wing angle swings as  flap_amp * sin(2*pi*f*t).
    side = +1 (right wing) or -1 (left wing).
    """
    theta = flap_amp * np.sin(2 * np.pi * flap_freq * t + phase0)                  # (T,)
    u = side * np.cos(theta) * np.sin(aspect) + np.sin(theta) * np.sin(elevation)  # wing direction on LOS
    return line_scatterer(u[:, None], 0.1 * wing_length, wing_length, wing_rcs, wavelength)


# ----------------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------------

@dataclass
class Target:
    range0: float = 10_000.0        # m, distance at t = 0
    radial_velocity: float = 0.0    # m/s along the LOS (+ = moving away, - = approaching)
    aspect: float = 0.0             # rad
    elevation: float = 0.0          # rad
    speed: float = 0.0              # m/s, total speed (what a tracker measures over several seconds)

    NAME: ClassVar[str] = "target"

    def parts(self, t: np.ndarray, wavelength: float) -> list[Part]:
        raise NotImplementedError

    def scatterers(self, t: np.ndarray, wavelength: float) -> tuple[np.ndarray, np.ndarray]:
        """Ranges and amplitudes, both (n_pulses, n_scatterers)."""
        parts = self.parts(t, wavelength)
        offsets = np.concatenate([p[0] for p in parts], axis=1)
        amps = np.concatenate([p[1] for p in parts], axis=1)
        bulk = self.range0 + self.radial_velocity * t
        return bulk[:, None] + offsets, amps

    @property
    def total_rcs(self) -> float:
        """Approximate body radar cross-section [m^2] (used for SNR scaling)."""
        raise NotImplementedError


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------

@dataclass
class Fighter(Target):
    """Fast jet. Fingerprint: Jet Engine Modulation (JEM) from compressor blades."""
    length: float = 16.0
    body_rcs: float = 5.0
    n_engines: int = 2
    n_engine_blades: int = 30
    engine_radius: float = 0.4
    engine_rot_rate: float = 150.0          # rev/s
    blade_tilt: float = np.deg2rad(15)      # simplified JEM: effective blade motion seen along the LOS
    blade_rcs: float = 0.02

    NAME: ClassVar[str] = "fighter"

    def parts(self, t, wavelength):
        parts = [body_points(t, self.length, self.body_rcs, self.aspect)]
        # The engine face is visible mainly from the front or rear
        visibility = abs(np.cos(self.aspect)) ** 2
        spacing = 1.2 * np.sin(self.aspect)  # twin engines sit side by side
        hubs = [0.0] if self.n_engines == 1 else [-spacing / 2, spacing / 2]
        for i, hub in enumerate(hubs):
            parts.append(rotor_blades(
                t, wavelength, self.n_engine_blades, self.engine_radius, self.engine_rot_rate * (1 + 0.01 * i),
                projection=np.sin(self.blade_tilt), blade_rcs=self.blade_rcs * visibility,
                hub_offset=hub, phase0=0.7 * i, root_ratio=0.35,
            ))
        return parts

    @property
    def total_rcs(self):
        return self.body_rcs

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Fighter":
        aspect = np.deg2rad(rng.uniform(0, 80))
        speed = rng.uniform(100, 500)          # approach/landing ~100 m/s up to supersonic
        return cls(
            range0=rng.uniform(5_000, 30_000),
            radial_velocity=-speed * np.cos(aspect),
            speed=speed,
            aspect=aspect,
            elevation=np.deg2rad(rng.uniform(0, 20)),
            length=rng.uniform(14, 22),
            body_rcs=rng.uniform(1, 10),
            n_engines=int(rng.choice([1, 2])),
            n_engine_blades=int(rng.integers(20, 41)),
            engine_radius=rng.uniform(0.3, 0.5),
            engine_rot_rate=rng.uniform(100, 250),
            blade_tilt=np.deg2rad(rng.uniform(10, 25)),
            blade_rcs=rng.uniform(0.005, 0.03),
        )


@dataclass
class Helicopter(Target):
    """Fingerprint: big main rotor blade flashes + fast tail rotor."""
    body_length: float = 12.0
    body_rcs: float = 10.0
    n_main_blades: int = 4
    main_radius: float = 6.5
    main_rot_rate: float = 5.0              # rev/s
    main_blade_rcs: float = 1.0
    n_tail_blades: int = 4
    tail_radius: float = 1.2
    tail_rot_rate: float = 25.0             # rev/s
    tail_blade_rcs: float = 0.1

    NAME: ClassVar[str] = "helicopter"

    def parts(self, t, wavelength):
        tail_hub = -0.8 * self.body_length * np.cos(self.aspect)
        return [
            body_points(t, self.body_length, self.body_rcs, self.aspect),
            # Main rotor: horizontal plane -> seen fully when the radar is level with it
            rotor_blades(t, wavelength, self.n_main_blades, self.main_radius, self.main_rot_rate,
                         projection=np.cos(self.elevation), blade_rcs=self.main_blade_rcs),
            # Tail rotor: vertical plane along the fuselage -> seen best nose-on or tail-on
            rotor_blades(t, wavelength, self.n_tail_blades, self.tail_radius, self.tail_rot_rate,
                         projection=abs(np.cos(self.aspect)), blade_rcs=self.tail_blade_rcs,
                         hub_offset=tail_hub),
        ]

    @property
    def total_rcs(self):
        return self.body_rcs

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Helicopter":
        aspect = np.deg2rad(rng.uniform(0, 180))
        speed = rng.uniform(0, 85)             # hover up to fast cruise
        main_radius = rng.uniform(5, 8)
        main_tip_speed = rng.uniform(180, 215)      # m/s, typical rotor tip speed
        tail_radius = rng.uniform(0.8, 1.5)
        tail_tip_speed = rng.uniform(170, 210)
        return cls(
            range0=rng.uniform(2_000, 20_000),
            radial_velocity=-speed * np.cos(aspect),
            speed=speed,
            aspect=aspect,
            elevation=np.deg2rad(rng.uniform(0, 20)),
            body_length=rng.uniform(10, 18),
            body_rcs=rng.uniform(3, 20),
            n_main_blades=int(rng.choice([2, 3, 4, 5])),
            main_radius=main_radius,
            main_rot_rate=main_tip_speed / (2 * np.pi * main_radius),
            main_blade_rcs=rng.uniform(5.0, 40.0),     # peak RCS at the blade flash (large flat blade)
            n_tail_blades=int(rng.choice([2, 4])),
            tail_radius=tail_radius,
            tail_rot_rate=tail_tip_speed / (2 * np.pi * tail_radius),
            tail_blade_rcs=rng.uniform(0.5, 3.0),
        )


@dataclass
class Drone(Target):
    """Quadcopter. Fingerprint: 4 small fast propellers."""
    arm_length: float = 0.25
    body_rcs: float = 0.02
    n_rotors: int = 4
    n_blades: int = 2
    prop_radius: float = 0.12
    prop_rot_rate: float = 100.0            # rev/s
    blade_rcs: float = 0.002

    NAME: ClassVar[str] = "drone"

    def parts(self, t, wavelength):
        parts = [body_points(t, 2 * self.arm_length, self.body_rcs, self.aspect, n_points=3)]
        for i in range(self.n_rotors):
            arm_angle = np.pi / 4 + i * 2 * np.pi / self.n_rotors
            hub = self.arm_length * np.cos(arm_angle - self.aspect)
            # Neighbouring props spin in opposite directions at slightly different speeds
            rate = self.prop_rot_rate * (1 + 0.03 * (i - 1.5)) * (1 if i % 2 == 0 else -1)
            parts.append(rotor_blades(
                t, wavelength, self.n_blades, self.prop_radius, rate,
                projection=np.cos(self.elevation), blade_rcs=self.blade_rcs,
                hub_offset=hub, phase0=1.3 * i,
            ))
        return parts

    @property
    def total_rcs(self):
        return self.body_rcs

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Drone":
        aspect = np.deg2rad(rng.uniform(0, 360))
        speed = rng.uniform(0, 30)             # hover up to fast racing drone
        return cls(
            range0=rng.uniform(500, 5_000),
            radial_velocity=-speed * np.cos(aspect),
            speed=speed,
            aspect=aspect,
            elevation=np.deg2rad(rng.uniform(0, 40)),
            arm_length=rng.uniform(0.15, 0.35),
            body_rcs=rng.uniform(0.005, 0.05),
            n_blades=int(rng.choice([2, 3])),
            prop_radius=rng.uniform(0.08, 0.2),
            prop_rot_rate=rng.uniform(80, 160),
            blade_rcs=rng.uniform(0.002, 0.01),
        )


@dataclass
class Bird(Target):
    """Fingerprint: slow wing flapping (low-frequency wavy pattern)."""
    body_rcs: float = 0.01
    wing_length: float = 0.3
    flap_freq: float = 5.0                  # flaps per second
    flap_amp: float = np.deg2rad(45)
    wing_rcs: float = 0.005

    NAME: ClassVar[str] = "bird"

    def parts(self, t, wavelength):
        wing = dict(wing_length=self.wing_length, flap_freq=self.flap_freq, flap_amp=self.flap_amp,
                    aspect=self.aspect, elevation=self.elevation, wing_rcs=self.wing_rcs)
        return [
            body_points(t, 0.3, self.body_rcs, self.aspect, n_points=2),
            flapping_wing(t, wavelength, side=+1, **wing),
            flapping_wing(t, wavelength, side=-1, **wing),
        ]

    @property
    def total_rcs(self):
        return self.body_rcs

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Bird":
        aspect = np.deg2rad(rng.uniform(0, 360))
        speed = rng.uniform(5, 25)
        wing_length = rng.uniform(0.15, 0.8)       # pigeon .. heron
        return cls(
            range0=rng.uniform(300, 3_000),
            radial_velocity=-speed * np.cos(aspect),
            speed=speed,
            aspect=aspect,
            elevation=np.deg2rad(rng.uniform(5, 45)),
            body_rcs=rng.uniform(0.001, 0.02),
            wing_length=wing_length,
            flap_freq=1.5 / wing_length * rng.uniform(0.8, 1.2),  # bigger birds flap slower
            flap_amp=np.deg2rad(rng.uniform(30, 60)),
            wing_rcs=rng.uniform(0.002, 0.01),
        )


@dataclass
class Human(Target):
    """
    Walking or running person (simplified gait model).
    Torso moves at the walking speed; arms and legs swing back and forth around it.
    During a stride the swinging foot moves up to ~2-3x faster than the body -> the
    typical human micro-Doppler: a strong torso line with periodic leg/arm "waves" around it.
    """
    gait_freq: float = 0.9                  # strides per second (one leg cycle)
    torso_rcs: float = 0.5
    leg_rcs: float = 0.08                   # each leg
    arm_rcs: float = 0.03                   # each arm
    running: bool = False

    NAME: ClassVar[str] = "human"

    def parts(self, t, wavelength):
        along = np.cos(self.aspect)                         # walking direction seen along the LOS
        w = 2 * np.pi * self.gait_freq
        # Swing amplitudes scale with speed: peak swing velocity ~ k * speed
        leg_amp = (2.2 if self.running else 1.5) * max(self.speed, 0.3) / w
        arm_amp = 0.5 * leg_amp
        torso = 0.02 * np.sin(2 * w * t) * along            # small body bounce (two steps per stride)
        parts = [(torso[:, None] + np.zeros((len(t), 2)),
                  np.broadcast_to(np.sqrt([self.torso_rcs, 0.05]), (len(t), 2)))]   # torso + head
        for side in (+1, -1):                               # left and right, opposite phase
            swing = np.sin(w * t + (0 if side > 0 else np.pi))
            # knee and foot (foot swings twice as far as the knee), hand (opposite to the same-side leg)
            offsets = np.stack([0.5 * leg_amp * swing, leg_amp * swing, -arm_amp * swing], axis=1) * along
            amps = np.sqrt([self.leg_rcs / 2, self.leg_rcs / 2, self.arm_rcs])
            parts.append((offsets, np.broadcast_to(amps, (len(t), 3))))
        return parts

    @property
    def total_rcs(self):
        return self.torso_rcs

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Human":
        running = bool(rng.random() < 0.3)
        speed = rng.uniform(2.5, 5.0) if running else rng.uniform(0.1, 2.0)   # almost still .. normal walk
        aspect = np.deg2rad(rng.uniform(0, 360))
        return cls(
            range0=rng.uniform(5, 100),
            radial_velocity=-speed * np.cos(aspect),
            aspect=aspect,
            elevation=np.deg2rad(rng.uniform(0, 10)),
            speed=speed,
            gait_freq=(rng.uniform(1.2, 1.6) if running else rng.uniform(0.7, 1.1)),
            torso_rcs=rng.uniform(0.2, 1.0),
            leg_rcs=rng.uniform(0.03, 0.15),
            arm_rcs=rng.uniform(0.01, 0.05),
            running=running,
        )


# ----------------------------------------------------------------------------
# Registry: add new targets here
# ----------------------------------------------------------------------------

# Targets of the airborne X-band demo (used by the main dataset generator)
TARGET_CLASSES: dict[str, type[Target]] = {
    cls.NAME: cls for cls in [Fighter, Helicopter, Drone, Bird]
}
# Every available target, including ones used only in other experiments (e.g. Human for the 77 GHz data)
ALL_TARGETS: dict[str, type[Target]] = {cls.NAME: cls for cls in [Fighter, Helicopter, Drone, Bird, Human]}


def random_target(name: str, rng: np.random.Generator) -> Target:
    return ALL_TARGETS[name].random(rng)


if __name__ == "__main__":
    from src.simulator.radar_config import RadarConfig

    cfg = RadarConfig()
    rng = np.random.default_rng(0)
    t = np.arange(cfg.n_pulses) * cfg.pri

    for name in TARGET_CLASSES:
        tgt = random_target(name, rng)
        ranges, amps = tgt.scatterers(t, cfg.wavelength)
        v = np.diff(ranges, axis=0) / cfg.pri               # radial velocity of every scatterer
        body_doppler = -2 * tgt.radial_velocity / cfg.wavelength
        micro_spread = 2 * (v.max() - v.min()) / cfg.wavelength
        print(f"{name:<11} scatterers={ranges.shape[1]:>3}  range={tgt.range0 / 1e3:5.1f} km  "
              f"speed={tgt.radial_velocity:7.1f} m/s  body Doppler={body_doppler / 1e3:6.2f} kHz  "
              f"micro-Doppler spread={micro_spread / 1e3:5.2f} kHz")
