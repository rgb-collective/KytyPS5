// Drops a game folder's clean page-cache pages (posix_fadvise DONTNEED, no root needed) so the
// next launch reads from the source disk. Prints how many bytes were resident before and after.
//   cc -O2 tools/iotrace/evict.c -o /tmp/iotrace_evict && /tmp/iotrace_evict <dir>
#define _GNU_SOURCE
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static unsigned long long g_before, g_after, g_files;

static unsigned long long Resident(int fd, off_t size) {
	if (size == 0) return 0;
	void* map = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
	if (map == MAP_FAILED) return 0;
	const long page = sysconf(_SC_PAGESIZE);
	size_t pages = (size + page - 1) / page;
	unsigned char* vec = malloc(pages);
	unsigned long long n = 0;
	if (vec && mincore(map, size, vec) == 0)
		for (size_t i = 0; i < pages; i++) n += vec[i] & 1;
	free(vec);
	munmap(map, size);
	return n * page;
}

static int Visit(const char* path, const struct stat* st, int type, struct FTW* ftw) {
	(void)ftw;
	if (type != FTW_F || !S_ISREG(st->st_mode)) return 0;
	int fd = open(path, O_RDONLY);
	if (fd < 0) return 0;
	g_before += Resident(fd, st->st_size);
	posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
	g_after += Resident(fd, st->st_size);
	g_files++;
	close(fd);
	return 0;
}

int main(int argc, char** argv) {
	if (argc < 2) { fprintf(stderr, "usage: %s dir...\n", argv[0]); return 2; }
	for (int i = 1; i < argc; i++) nftw(argv[i], Visit, 64, FTW_PHYS);
	printf("files %llu resident before %.1f MB after %.1f MB\n", g_files, g_before / 1e6,
	       g_after / 1e6);
	return 0;
}
