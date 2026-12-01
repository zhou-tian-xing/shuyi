// Compile the main engine's exact endgame solver into this target.  As with the
// protocol JSON bridge, keeping the .cpp include local avoids CMake object paths
// under the repository's non-ASCII directory.
#include "../../engine/src/endgame.cpp"
