# music-discovery

Weekly Navidrome playlists of songs that sound alike: two of songs never played and two of songs
rarely played, plus "Top Songs This Month". It uses AudioMuse-AI's sound fingerprints and
Navidrome's play counts.

Needs Python 3 with numpy, a Navidrome server, and AudioMuse-AI's PostgreSQL in a podman
container (the script reads it with `podman exec`, so it runs as root).

```sh
music-discovery.py --url http://127.0.0.1:4533 --dry-run   # print a set, change nothing
```

On czes it runs every Monday from `modules/server/music-discovery.nix` in the dotfiles.
