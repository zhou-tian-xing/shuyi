// The protocol JSON writer is owned by the main engine.  Including the .cpp here
// (instead of listing the out-of-tree file in CMake) keeps the object path
// inside this ASCII-named build tree; the repository directory itself contains
// non-ASCII characters and Ninja cannot create object directories under it.
#include "../../engine/src/protocol_json.cpp"
