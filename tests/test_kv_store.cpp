// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/kv_store.h"

#include <doctest/doctest.h>
#include <filesystem>
#include <fstream>
#include <thread>

namespace {

std::filesystem::path fresh_dir(const char* name) {
    auto d = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    std::filesystem::create_directories(d);
    return d;
}

void write_bytes(const std::filesystem::path& p, size_t n) {
    std::ofstream f(p, std::ios::binary);
    const std::string chunk(n, 'x');
    f << chunk;
}

} // namespace

TEST_CASE("KvStore::valid_id refuses anything that is not a plain identifier") {
    using xllama::KvStore;
    CHECK(KvStore::valid_id("a1b2-c3d4_e5"));
    CHECK_FALSE(KvStore::valid_id(""));
    // Path traversal is the reason this function exists: ids come from the UI.
    CHECK_FALSE(KvStore::valid_id(".."));
    CHECK_FALSE(KvStore::valid_id("../../etc/passwd"));
    CHECK_FALSE(KvStore::valid_id("a/b"));
    CHECK_FALSE(KvStore::valid_id("a\\b"));
    CHECK_FALSE(KvStore::valid_id("a b"));
    CHECK_FALSE(KvStore::valid_id(std::string(65, 'a')));
}

TEST_CASE("KvStore::path_for stays inside the directory") {
    const auto dir = fresh_dir("xllama-kvstore-path");
    const xllama::KvStore store{dir.string()};
    const std::string p = store.path_for("conv-1");
    CHECK(p.find(dir.string()) == 0);
    CHECK(p.substr(p.size() - 3) == ".kv");
    CHECK(store.path_for("../escape").empty());
    CHECK(xllama::KvStore{""}.path_for("conv-1").empty());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("KvStore::prune keeps the newest snapshots within both caps") {
    const auto dir = fresh_dir("xllama-kvstore-prune");
    const xllama::KvStore store{dir.string()};

    // Distinct mtimes: the eviction order is least-recently-modified first.
    // Set them explicitly instead of sleeping: the CI container's filesystem
    // can expose coarse timestamps, which would turn the tie-break (key order)
    // into the eviction order and make the test flaky.
    const auto base = std::filesystem::file_time_type::clock::now() - std::chrono::hours(6);
    int slot = 0;
    for (const char* id : {"old", "mid", "new"}) {
        write_bytes(store.path_for(id), 1024);
        std::error_code time_ec;
        std::filesystem::last_write_time(store.path_for(id), base + std::chrono::hours(slot++));
        CHECK_FALSE(time_ec);
    }
    // Read the stamps back: a filesystem that clamps timestamps would make the
    // eviction order fall back to the key tie-break and this test would fail
    // later with a confusing survivor.
    std::error_code read_ec;
    const auto t_old = std::filesystem::last_write_time(store.path_for("old"), read_ec);
    const auto t_mid = std::filesystem::last_write_time(store.path_for("mid"), read_ec);
    const auto t_new = std::filesystem::last_write_time(store.path_for("new"), read_ec);
    CHECK_FALSE(read_ec);
    CHECK(t_old < t_mid);
    CHECK(t_mid < t_new);
    // An interrupted save leaves a .tmp behind; pruning must clear it.
    write_bytes(dir / "leftover.kv.tmp", 4096);

    store.prune(/*max_files=*/2, /*max_bytes=*/xllama::kKvStoreMaxBytes);
    CHECK_FALSE(std::filesystem::exists(store.path_for("old")));
    CHECK(std::filesystem::exists(store.path_for("mid")));
    CHECK(std::filesystem::exists(store.path_for("new")));
    CHECK_FALSE(std::filesystem::exists(dir / "leftover.kv.tmp"));
    CHECK(store.total_bytes() == 2048);

    // The byte cap bites before the file cap when snapshots are large.
    store.prune(/*max_files=*/10, /*max_bytes=*/1500);
    CHECK(store.total_bytes() == 1024);
    CHECK(std::filesystem::exists(store.path_for("new")));

    store.erase("new");
    CHECK(store.total_bytes() == 0);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("KV snapshots survive an app restart and evict by sidecar LRU") {
    // C6/Pithos prompt reuse: after the process is killed the files are the
    // only continuity. A fresh KvStore has no in-memory LRU list, so eviction
    // must come from the checksummed sidecars, not from a table lost on exit.
    const auto dir = fresh_dir("xllama-kvstore-restart");
    const xllama::KvStore first{dir.string()};
    for (const char* id : {"conv-a", "conv-b"})
        write_bytes(first.path_for(id), 512);
    xllama::KvStore::Manifest older;
    older.key = "conv-a";
    older.state_bytes = 512;
    older.n_tokens = 8;
    older.last_used_us = 100;
    xllama::KvStore::Manifest newer = older;
    newer.key = "conv-b";
    newer.last_used_us = 200;
    REQUIRE(first.write_manifest("conv-a", older, nullptr));
    REQUIRE(first.write_manifest("conv-b", newer, nullptr));

    const xllama::KvStore restarted{dir.string()};
    CHECK(restarted.total_bytes() == 1024);
    CHECK(restarted.path_for("conv-b") == first.path_for("conv-b"));
    xllama::KvStore::Manifest adopted;
    REQUIRE(restarted.read_manifest("conv-b", &adopted, nullptr));
    CHECK(adopted.last_used_us == 200);

    CHECK(restarted.touch("conv-b"));
    CHECK(restarted.read_manifest("conv-b", &adopted, nullptr));
    CHECK(adopted.last_used_us > 200); // reuse after restart refreshes the stamp

    restarted.prune(xllama::KvStore::Budget{/*max_files=*/1, xllama::kKvStoreMaxBytes});
    CHECK(restarted.total_bytes() == 512);
    const bool a = std::filesystem::exists(first.path_for("conv-a"));
    const bool b = std::filesystem::exists(first.path_for("conv-b"));
    CHECK(a != b); // exactly one snapshot survives the restart budget
    const char* survivor = b ? "conv-b" : "conv-a";
    CHECK(std::filesystem::exists(first.manifest_path_for(survivor)));
    xllama::KvStore::Manifest survived;
    REQUIRE(restarted.read_manifest(survivor, &survived, nullptr));
    CHECK(survived.n_tokens == 8); // the survivor's metadata is intact

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("KvStore tolerates a missing directory") {
    const xllama::KvStore store{
        (std::filesystem::temp_directory_path() / "xllama-kv-absent").string()};
    CHECK(store.total_bytes() == 0);
    store.prune(xllama::kKvStoreMaxFiles, xllama::kKvStoreMaxBytes); // must not throw
    store.erase("whatever");
}
