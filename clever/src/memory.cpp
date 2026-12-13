#include <cstdlib>
#include <cstring>
#include <stdlib.h> // posix_memalign (available on Android API 17+)

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

#include "memory.h"

namespace
{
#if defined(_WIN32)
// windows gives 2 mb pages only to an account with the "lock pages in memory" right, and only after
// the process has switched that right on. null when it won't, which is the usual case
void* alloc_big_pages(size_t size)
{
    size_t page = GetLargePageMinimum();
    HANDLE token;
    if (page == 0 || !OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token))
    {
        return nullptr;
    }
    TOKEN_PRIVILEGES rights{};
    rights.PrivilegeCount = 1;
    rights.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    // adjusting succeeds even when the account doesn't have the right, the last error tells
    void* table = nullptr;
    if (LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &rights.Privileges[0].Luid)
        && AdjustTokenPrivileges(token, FALSE, &rights, 0, nullptr, nullptr)
        && GetLastError() == ERROR_SUCCESS)
    {
        size = (size + page - 1) / page * page;
        table = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
    }
    CloseHandle(token);
    return table;
}
#endif

}
void* alloc_table(size_t bytes)
{
    constexpr size_t big_page = 2 << 20;
    size_t size = (bytes + big_page - 1) / big_page * big_page;
#if defined(_WIN32)
    // without big pages it starts on a 64 kb boundary, which is all the hash table's slots need
    void* table = alloc_big_pages(size);
    if (table == nullptr)
    {
        table = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
#else
    // aligned_alloc is unavailable in older Android API levels. POSIX memalign is
    // available on Android API 17+ and preserves the required 2 MiB alignment.
    // posix_memalign allocations can be released with std::free, like aligned_alloc.
    void* table = nullptr;
    if (::posix_memalign(&table, big_page, size) != 0)
    {
        table = nullptr;
    }
#endif
    if (table == nullptr)
    {
        return nullptr;
    }
#if defined(__linux__)
    // only pages touched after this come as big ones, so it goes before the zeroing
    madvise(table, size, MADV_HUGEPAGE);
#endif

    std::memset(table, 0, size);
    return table;
}

void free_table(void* table)
{
#if defined(_WIN32)
    if (table != nullptr)
    {
        VirtualFree(table, 0, MEM_RELEASE);
    }
#else
    std::free(table);
#endif
}
