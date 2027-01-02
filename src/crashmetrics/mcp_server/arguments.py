"""Types of the tool arguments, with the descriptions the AI reads."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

Deck = Annotated[
    str, Field(description="Main keyword file as list_files names it (decks/car.k)")
]
Run = Annotated[
    str, Field(description="Run folder as list_files names it (runs/loop12)")
]
Source = Annotated[
    str,
    Field(
        description="Run folder, or ISO-MME test (its folder, .mme or .zip file), "
        "as list_files names it"
    ),
]
ChannelName = Annotated[
    str,
    Field(
        description="Run: '<output> <channel> <ID>', for example "
        "'nodout x_acceleration 1001'. ISO-MME test: the channel code. "
        "list_channels gives both"
    ),
]
SignedChannel = Annotated[
    str,
    Field(
        description="Channel as in list_channels ('secforc z_force 1' or a test code); "
        "'-' before it reverses its sign. Empty: found by its code in an ISO-MME test"
    ),
]
CurveName = Annotated[str, Field(description="'<output> <channel> <ID>'")]
Position = Annotated[
    str,
    Field(
        description="Seat of the dummy in an ISO-MME test: 1 driver, 3 front "
        "passenger. Only for channels that are not given",
        pattern="^[0-9]$",
    ),
]
UnitSystem = Literal["mm-ms-kg", "mm-s-t", "mm-s-kg", "m-s-kg"]
Units = Annotated[
    UnitSystem,
    Field(
        description="Unit system of the model: mm-ms-kg (kN), mm-s-t (N, MPa), "
        "mm-s-kg or m-s-kg. A wrong one gives wrong results: ask if unsure"
    ),
]
Parts = Annotated[
    list[int | str] | None,
    Field(description="Part IDs or title patterns ('*rail*'); empty: all parts"),
]
Reference = Annotated[
    list[int | str] | None,
    Field(
        description="Parts that do not deform (rear floor, B-pillar base), by ID or "
        "title pattern: displacements are measured from them. Empty: from the ground"
    ),
]
ShellThickness = Annotated[
    dict[int, float] | None,
    Field(
        description="Shell thickness by part ID, for parts without one in the file "
        "(rigid ones, or ENGFLG 2). Ask the user for it"
    ),
]
Rows = Annotated[int, Field(description="Rows per table", ge=1, le=100)]
Every = Annotated[
    int, Field(description="Read every N-th state (faster on large models)", ge=1)
]
Cfc = Annotated[
    float, Field(description="SAE J211 filter class (60, 180, 600, 1000); 0: none")
]


class FrontalValues(BaseModel):
    """Results of a Hybrid III 50th in the 64 km/h offset frontal test."""

    hic15: float | None = Field(None, description="HIC15 (needed with a hard contact)")
    head_a3ms_g: float | None = Field(
        None, description="Head 3 ms clip, g (needed with a hard contact)"
    )
    head_hard_contact: bool = Field(True, description="Did the head hit hard")
    neck_shear_n: float = Field(description="Peak neck shear force, N")
    neck_tension_n: float = Field(description="Peak neck tension, N")
    neck_extension_nm: float = Field(description="Peak neck extension moment, N m")
    chest_compression_mm: float
    viscous_criterion: float = Field(description="Chest VC, m/s")
    femur_force_left_n: float = Field(description="Peak femur compression, N")
    femur_force_right_n: float
    knee_slider_left_mm: float
    knee_slider_right_mm: float
    tibia_index_left: float = Field(description="Worst of upper and lower tibia")
    tibia_index_right: float
    tibia_force_left_n: float = Field(description="Peak tibia compression, N")
    tibia_force_right_n: float
    pedal_rearward_mm: float | None = Field(
        None, description="Worst rearward pedal displacement (needed for the driver)"
    )
    modifiers: dict[str, float] = Field(
        default_factory=dict,
        description="Penalty points per region: head, neck, chest, knee_left, "
        "knee_right, lower_leg_left, lower_leg_right, foot",
    )


class EuroNcapValues(BaseModel):
    """Results of one dummy in a Euro NCAP 2026 test: only what its dummy has, the
    worst of left and right."""

    hic15: float | None = None
    head_a3ms_g: float | None = Field(None, description="Head 3 ms clip, g")
    head_hard_contact: bool = Field(
        description="Did the head hit something hard (peak above 80 g, or seen on film)"
    )
    neck_shear_n: float | None = None
    neck_tension_n: float | None = None
    neck_extension_nm: float | None = None
    chest_compression_mm: float | None = None
    viscous_criterion: float | None = Field(None, description="Chest VC, m/s (frontal)")
    chest_a3ms_g: float | None = Field(
        None, description="Chest 3 ms clip, g (Q dummies)"
    )
    abdomen_compression_mm: float | None = None
    acetabulum_force_n: float | None = Field(None, description="THOR")
    femur_force_n: float | None = Field(None, description="Peak compression, positive")
    knee_displacement_mm: float | None = None
    tibia_index: float | None = None
    tibia_force_n: float | None = None
    pubic_force_n: float | None = Field(None, description="WorldSID")
    shoulder_force_n: float | None = Field(None, description="WorldSID")
    chest_vc: float | None = Field(None, description="WorldSID rib VC, m/s")
    abdomen_vc: float | None = Field(None, description="WorldSID rib VC, m/s")
    modifiers: dict[str, float] = Field(
        default_factory=dict,
        description="Penalty per body region in % of its points, as in the report: "
        "head_neck, chest_abdomen, knee_femur_pelvis, lower_leg (frontal, adults); "
        "head, neck, chest, abdomen, pelvis (side and children)",
    )


class SideValues(BaseModel):
    """Results of the ES-2 in the 50 km/h side test."""

    hic15: float
    head_a3ms_g: float
    rib_deflection_mm: float = Field(description="Worst rib")
    rib_vc: float = Field(description="Worst rib VC, m/s")
    abdominal_force_n: float = Field(description="Sum of the three load cells")
    pubic_force_n: float
    modifiers: dict[str, float] = Field(
        default_factory=dict,
        description="Penalty points per region: head, chest, abdomen, pelvis",
    )
