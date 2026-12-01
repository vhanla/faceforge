// Face library persistence (see faces_db.hpp). The index is a small JSON file
// written by hand like config.cpp / video.cpp, with the ArcFace embedding and
// the 72x72 crop stored so the library survives restarts without the engine.

#include "faces_db.hpp"

#include "config.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace app {

namespace {

// ---- base64 (embeddings) ---------------------------------------------------

const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64Encode(const uint8_t* data, size_t n) {
    std::string out;
    out.reserve(((n + 2) / 3) * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t b = static_cast<uint32_t>(data[i]) << 16 |
                           (i + 1 < n ? static_cast<uint32_t>(data[i + 1]) << 8 : 0) |
                           (i + 2 < n ? static_cast<uint32_t>(data[i + 2]) : 0);
        out.push_back(kB64[(b >> 18) & 63]);
        out.push_back(kB64[(b >> 12) & 63]);
        out.push_back(i + 1 < n ? kB64[(b >> 6) & 63] : '=');
        out.push_back(i + 2 < n ? kB64[b & 63] : '=');
    }
    return out;
}

int b64Index(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::vector<uint8_t> b64Decode(const std::string& s) {
    std::vector<uint8_t> out;
    out.reserve(s.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (char c : s) {
        const int v = b64Index(c);
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xff));
        }
    }
    return out;
}

// ---- JSON helpers ----------------------------------------------------------

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

// Minimal recursive JSON value, enough for the index file.
struct JVal {
    enum class T { Null, Bool, Num, Str, Arr, Obj } t = T::Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(const char* key) const {
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    std::string strOr(const char* key, const char* def = "") const {
        const JVal* v = get(key);
        return v && v->t == T::Str ? v->str : def;
    }
    double numOr(const char* key, double def = 0) const {
        const JVal* v = get(key);
        return v && v->t == T::Num ? v->num : def;
    }
    bool boolOr(const char* key, bool def = false) const {
        const JVal* v = get(key);
        return v && v->t == T::Bool ? v->b : def;
    }
};

struct JParser {
    const std::string& s;
    size_t i = 0;
    bool ok = true;

    explicit JParser(const std::string& text) : s(text) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (s.compare(i, n, w) != 0) return false;
        i += n;
        return true;
    }
    std::string string() {
        std::string out;
        if (i >= s.size() || s[i] != '"') { ok = false; return out; }
        ++i;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\' && i < s.size()) {
                const char e = s[i++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u': {
                        if (i + 4 <= s.size()) {
                            uint32_t cp = 0;
                            for (int k = 0; k < 4; ++k) {
                                const char h = s[i + k];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= h - '0';
                                else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
                                else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
                            }
                            i += 4;
                            if (cp < 0x80) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                            } else {
                                out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (i < s.size()) ++i; // closing quote
        return out;
    }
    JVal value() {
        JVal v;
        ws();
        if (i >= s.size()) { ok = false; return v; }
        const char c = s[i];
        if (c == '{') {
            v.t = JVal::T::Obj;
            ++i;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (i < s.size() && ok) {
                ws();
                std::string key = string();
                ws();
                if (i >= s.size() || s[i] != ':') { ok = false; break; }
                ++i;
                v.obj.emplace_back(std::move(key), value());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                ok = false;
                break;
            }
        } else if (c == '[') {
            v.t = JVal::T::Arr;
            ++i;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (i < s.size() && ok) {
                v.arr.push_back(value());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                ok = false;
                break;
            }
        } else if (c == '"') {
            v.t = JVal::T::Str;
            v.str = string();
        } else if (lit("true")) {
            v.t = JVal::T::Bool;
            v.b = true;
        } else if (lit("false")) {
            v.t = JVal::T::Bool;
            v.b = false;
        } else if (lit("null")) {
            v.t = JVal::T::Null;
        } else {
            v.t = JVal::T::Num;
            const size_t start = i;
            if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
            while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.' ||
                                    s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-'))
                ++i;
            if (i == start) { ok = false; return v; }
            v.num = std::atof(s.substr(start, i - start).c_str());
        }
        return v;
    }
};

} // namespace

bool FaceDb::mkdirs() const {
    if (dir_.empty()) return false;
    // ff_fs_mkdirs is a no-op success when the directory already exists.
    if (ff_fs_mkdirs(dir_.c_str()) != 0) return false;
    const std::string crops = config::join(dir_, "crops");
    return ff_fs_mkdirs(crops.c_str()) == 0;
}

std::string FaceDb::cropPath(const std::string& id) const {
    return config::join(config::join(dir_, "crops"), id + ".png");
}

std::string FaceDb::makeId() {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "f-%lld", static_cast<long long>(next_seq_));
    return buf;
}

const FaceEntry* FaceDb::byId(const std::string& id) const {
    for (const FaceEntry& e : entries_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

int FaceDb::indexOf(const std::string& id) const {
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].id == id) return static_cast<int>(i);
    }
    return -1;
}

bool FaceDb::load() {
    entries_.clear();
    next_seq_ = 1;
    if (dir_.empty()) return false;
    std::vector<uint8_t> bytes;
    const std::string index = config::join(dir_, "index.json");
    if (!ff::readFile(index.c_str(), bytes) || bytes.empty()) return false;
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    JParser p(text);
    JVal root = p.value();
    if (!p.ok || root.t != JVal::T::Obj) return false;

    next_seq_ = static_cast<int64_t>(root.numOr("next_seq", 1));
    const JVal* faces = root.get("faces");
    if (!faces || faces->t != JVal::T::Arr) return true;

    for (const JVal& f : faces->arr) {
        if (f.t != JVal::T::Obj) continue;
        FaceEntry e;
        e.id = f.strOr("id");
        e.name = f.strOr("name");
        e.character = f.strOr("character");
        e.group = f.strOr("group");
        e.subgroup = f.strOr("subgroup");
        e.expression = f.strOr("expression");
        e.tags = f.strOr("tags");
        e.source = f.strOr("source");
        e.favorite = f.boolOr("favorite");
        e.seq = static_cast<int64_t>(f.numOr("seq", 0));
        if (e.id.empty()) continue;
        const std::string b64 = f.strOr("embedding");
        const std::vector<uint8_t> raw = b64Decode(b64);
        if (raw.size() >= sizeof(e.embedding)) {
            std::memcpy(e.embedding, raw.data(), sizeof(e.embedding));
        }
        e.thumb = ff::Image::load(cropPath(e.id).c_str());
        entries_.push_back(std::move(e));
        if (entries_.back().seq >= next_seq_) next_seq_ = entries_.back().seq + 1;
    }
    return true;
}

bool FaceDb::save() const {
    if (dir_.empty()) return false;
    if (!mkdirs()) return false;
    std::ostringstream o;
    o << "{\n  \"version\": 1,\n";
    o << "  \"next_seq\": " << next_seq_ << ",\n";
    o << "  \"faces\": [";
    for (size_t i = 0; i < entries_.size(); ++i) {
        const FaceEntry& e = entries_[i];
        o << (i ? ",\n" : "\n");
        o << "    {";
        o << "\"id\": \"" << jsonEscape(e.id) << "\", ";
        o << "\"name\": \"" << jsonEscape(e.name) << "\", ";
        o << "\"character\": \"" << jsonEscape(e.character) << "\", ";
        o << "\"group\": \"" << jsonEscape(e.group) << "\", ";
        o << "\"subgroup\": \"" << jsonEscape(e.subgroup) << "\", ";
        o << "\"expression\": \"" << jsonEscape(e.expression) << "\", ";
        o << "\"tags\": \"" << jsonEscape(e.tags) << "\", ";
        o << "\"source\": \"" << jsonEscape(e.source) << "\", ";
        o << "\"favorite\": " << (e.favorite ? "true" : "false") << ", ";
        o << "\"seq\": " << e.seq << ", ";
        o << "\"embedding\": \""
          << b64Encode(reinterpret_cast<const uint8_t*>(e.embedding), sizeof(e.embedding))
          << "\"";
        o << "}";
    }
    o << (entries_.empty() ? "" : "\n  ") << "]\n}\n";

    const std::string text = o.str();
    const std::string index = config::join(dir_, "index.json");
    return ff::writeFile(index.c_str(), reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

std::string FaceDb::add(FaceEntry e) {
    if (!mkdirs()) return std::string();
    if (e.id.empty()) e.id = makeId();
    if (e.seq <= 0) e.seq = next_seq_;

    if (e.thumb.valid()) {
        std::vector<uint8_t> png;
        if (!e.thumb.encodePng(png)) return std::string();
        if (!ff::writeFile(cropPath(e.id).c_str(), png.data(), png.size())) return std::string();
    }
    // Keep the crop in memory for this session so the UI can upload the
    // library thumbnail without re-reading it from disk; the persistent copy
    // lives in the crop PNG written above.
    if (e.seq >= next_seq_) next_seq_ = e.seq + 1;
    entries_.push_back(std::move(e));
    if (!save()) return std::string();
    return entries_.back().id;
}

bool FaceDb::update(const FaceEntry& e) {
    for (FaceEntry& cur : entries_) {
        if (cur.id != e.id) continue;
        cur.name = e.name;
        cur.character = e.character;
        cur.group = e.group;
        cur.subgroup = e.subgroup;
        cur.expression = e.expression;
        cur.tags = e.tags;
        cur.source = e.source;
        cur.favorite = e.favorite;
        return save();
    }
    return false;
}

bool FaceDb::remove(const std::string& id) {
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].id != id) continue;
        entries_.erase(entries_.begin() + static_cast<long>(i));
        const std::string crop = cropPath(id);
        if (ff_file_exists(crop.c_str()) != 0) {
            std::remove(crop.c_str());
        }
        return save();
    }
    return false;
}

} // namespace app
