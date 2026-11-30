#pragma once
// Persistent face library ("Faces" manager database).
//
// Each entry is one selectable face: an ArcFace embedding, a 72x72 crop and
// metadata (name, character, group/subgroup, expression, tags and source). The
// database lives in a directory as a JSON index plus one PNG crop per entry, so
// it stays readable and diffable like settings.json and the video project.
//
// The database is engine-independent: embeddings and crops are read from disk
// without running any model, so the library and its pickers work before models
// are loaded. Writing an embedding only ever happens after the worker produced
// it (detect + embed), never here.

#include <cstdint>
#include <string>
#include <vector>

#include "ff.hpp"

namespace app {

// Two-level grouping (group > subgroup) plus a free tag list, matching the
// library UI. The expression field distinguishes variants of the same character
// so a restore can prefer the matching gesture.
struct FaceEntry {
    std::string id;         // stable id, e.g. "f-3" (assigned by add when empty)
    std::string name;       // display name ("Tony Stark")
    std::string character;  // character/alias, links expression variants
    std::string group;      // top-level group ("Marvel")
    std::string subgroup;   // second level ("Avengers")
    std::string expression; // "neutral", "smile", ...
    std::string tags;       // comma-separated free tags
    std::string source;     // original image path (may be empty)
    bool favorite = false;
    int64_t seq = 0;        // creation order, gives a stable library order
    float embedding[512] = {};
    // Transient: set when adding so add() can write the crop PNG; cleared once
    // the crop is on disk. load() fills it from disk before the caller claims it.
    ff::Image thumb;
};

class FaceDb {
public:
    void setDir(const std::string& dir) { dir_ = dir; }
    const std::string& dir() const { return dir_; }

    // Reads <dir>/index.json. A missing directory or corrupt file yields an
    // empty library and returns false.
    bool load();
    // Writes <dir>/index.json (metadata only; crops are written by add()).
    bool save() const;

    const std::vector<FaceEntry>& entries() const { return entries_; }
    // Non-const access so App can claim each loaded thumbnail after startup.
    std::vector<FaceEntry>& entriesMutable() { return entries_; }
    int count() const { return static_cast<int>(entries_.size()); }
    const FaceEntry* byId(const std::string& id) const;
    int indexOf(const std::string& id) const;

    // Appends an entry, assigning a fresh id when empty and writing its crop.
    // Returns the final id, or "" when the crop/index could not be written.
    std::string add(FaceEntry e);
    // Replaces the metadata of an existing entry (matched by id) and saves.
    bool update(const FaceEntry& e);
    bool remove(const std::string& id);

private:
    std::string dir_;
    std::vector<FaceEntry> entries_;
    int64_t next_seq_ = 1;

    bool mkdirs() const;
    std::string cropPath(const std::string& id) const;
    std::string makeId();
};

} // namespace app
