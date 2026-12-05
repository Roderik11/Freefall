-- The server's store, first version (SERVER_PLAN.md step 7). An account is a character, for good: the account's id
-- is the character's key and every item's owner. Times are UTC, ISO 8601 text ("2026-12-05T14:03:22.123Z").

-- Who may play: a name (unique whatever its case: name_key is the name upper-cased) tied to the key on the player's PC,
-- kept as a PBKDF2 hash ("pbkdf2-sha256$<iterations>$<salt>$<hash>", base64)
CREATE TABLE accounts (
    id        INTEGER PRIMARY KEY,
    name      TEXT    NOT NULL,
    name_key  TEXT    NOT NULL UNIQUE,
    key_hash  TEXT    NOT NULL,
    created   TEXT    NOT NULL,
    last_seen TEXT    NOT NULL
);

-- The character without its items: game code's document (the PlayerRecord's YAML)
CREATE TABLE characters (
    account  INTEGER PRIMARY KEY REFERENCES accounts(id),
    document TEXT    NOT NULL,
    saved_at TEXT    NOT NULL
);

-- Every item one row with one place (game code's encoding: "pack:page:x:y", "worn:slotGuid:index", "bank:page:x:y"),
-- its definition's GUID, the count and the rest of the instance (rolls, affixes, durability, ...) as YAML
CREATE TABLE items (
    id         INTEGER PRIMARY KEY,
    account    INTEGER NOT NULL REFERENCES accounts(id),
    place      TEXT    NOT NULL,
    definition TEXT    NOT NULL,
    count      INTEGER NOT NULL,
    data       TEXT    NOT NULL
);
CREATE INDEX items_by_account ON items(account);

-- Numbers handed out in blocks: 'item' is the first item id not yet reserved (ids reserved and never used are skipped,
-- never handed out again)
CREATE TABLE counters (
    name  TEXT    PRIMARY KEY,
    value INTEGER NOT NULL
);
INSERT INTO counters (name, value) VALUES ('item', 1);
