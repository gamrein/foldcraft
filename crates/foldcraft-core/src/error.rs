use std::fmt;

/// Structured errors returned by the FoldCraft core engine.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreError {
    EmptyMesh,
    DegenerateMesh,
    InvalidVertexIndex { face_index: usize, vertex_index: usize, vertex_count: usize },
    NonFiniteCoordinate { vertex_index: usize },
    NoMeshLoaded,
    InvalidEdgeIndex { edge_id: usize, edge_count: usize },
    InvalidIslandIndex { island_id: usize, island_count: usize },
    InvalidScale(f64),
    NothingToUndo,
    NothingToRedo,
    NoCutIntersection,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "mesh has no vertices or faces"),
            Self::DegenerateMesh => write!(f, "mesh contains only degenerate zero-area faces"),
            Self::InvalidVertexIndex {
                face_index,
                vertex_index,
                vertex_count,
            } => write!(
                f,
                "face {face_index} references vertex {vertex_index}, but mesh has only {vertex_count} vertices"
            ),
            Self::NonFiniteCoordinate { vertex_index } => {
                write!(f, "vertex {vertex_index} has non-finite coordinates")
            }
            Self::NoMeshLoaded => write!(f, "no 3D mesh is currently loaded in the document"),
            Self::InvalidEdgeIndex {
                edge_id,
                edge_count,
            } => write!(
                f,
                "edge {edge_id} out of bounds (mesh has {edge_count} edges)"
            ),
            Self::InvalidIslandIndex {
                island_id,
                island_count,
            } => write!(
                f,
                "island {island_id} out of bounds (pattern has {island_count} islands)"
            ),
            Self::InvalidScale(s) => write!(f, "invalid scale value: {s} (must be finite and > 0)"),
            Self::NothingToUndo => write!(f, "nothing to undo"),
            Self::NothingToRedo => write!(f, "nothing to redo"),
            Self::NoCutIntersection => write!(f, "Schnittlinie hat keine Fläche getroffen"),
        }
    }
}

impl std::error::Error for CoreError {}
