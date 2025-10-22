//! x64-specific implementation of page table management, including paging structures and address translation.
//!
//! ## License
//!
//! Copyright (c) Rivos, Inc.
//!
//! SPDX-License-Identifier: Apache-2.0
//!
#[allow(unused_imports)]
use core::arch::asm;
use core::mem;
use core::ptr;

mod structs;
use structs::*;

use crate::{
    MemoryAttributes, PageTable, PagingType, PtResult,
    arch::PageTableHal,
    page_allocator::PageAllocator,
    paging::PageTableInternal,
    structs::{PAGE_SIZE, PageLevel, SIZE_1GB, SIZE_2MB, SIZE_4KB, SIZE_512GB, VirtualAddress},
};

pub const SATP_PPN_SHIFT: u64 = 12;
pub const SATP_PPN_MASK: u64 = 0x3ff;

pub const LVL5: PageLevel = PageLevel::Level5;
pub const LVL4: PageLevel = PageLevel::Level4;
pub const LVL3: PageLevel = PageLevel::Level3;
pub const LVL2: PageLevel = PageLevel::Level2;
pub const LVL1: PageLevel = PageLevel::Level1;

// Maximum number of entries in a page table (512)
pub const MAX_ENTRIES: usize = (PAGE_SIZE as usize / mem::size_of::<usize>()) as usize;

pub struct Riscv64PageTable<P: PageAllocator> {
    internal: PageTableInternal<P, PageTableArchRiscv64>,
}

impl<P: PageAllocator> Riscv64PageTable<P> {
    pub fn new(page_allocator: P, paging_type: PagingType) -> PtResult<Self> {
        let internal = PageTableInternal::new(page_allocator, paging_type)?;
        Ok(Self { internal })
    }

    /// blah blah blah
    pub unsafe fn from_existing(base: u64, page_allocator: P, paging_type: PagingType) -> PtResult<Self> {
        let internal = unsafe { PageTableInternal::from_existing(base, page_allocator, paging_type)? };
        Ok(Self { internal })
    }

    pub fn into_page_table_root(self) -> u64 {
        self.internal.into_page_table_root()
    }
}

impl<P: PageAllocator> PageTable for Riscv64PageTable<P> {
    fn map_memory_region(
        &mut self,
        address: u64,
        size: u64,
        attributes: crate::MemoryAttributes,
    ) -> crate::PtResult<()> {
        check_canonical_range(address, size, self.internal.paging_type)?;
        self.internal.map_memory_region(address, size, attributes)
    }

    fn unmap_memory_region(&mut self, address: u64, size: u64) -> crate::PtResult<()> {
        check_canonical_range(address, size, self.internal.paging_type)?;
        self.internal.unmap_memory_region(address, size)
    }

    fn install_page_table(&mut self) -> crate::PtResult<()> {
        self.internal.install_page_table()
    }

    fn query_memory_region(&self, address: u64, size: u64) -> crate::PtResult<crate::MemoryAttributes> {
        check_canonical_range(address, size, self.internal.paging_type)?;
        self.internal.query_memory_region(address, size)
    }

    fn dump_page_tables(&self, address: u64, size: u64) -> PtResult<()> {
        self.internal.dump_page_tables(address, size)
    }
}

pub(crate) fn invalidate_tlb(va: VirtualAddress) {
    let _va: u64 = va.into();
    let _asid: u64 = 0;

    // SAFETY: inline asm is inherently unsafe because Rust can't reason about it. In this case we are invalidating
    // the TLB, which is a safe operation.
    #[cfg(all(not(test), target_arch = "riscv64"))]
    unsafe {
        asm!(
            "sfence.vma {}, {}",
            in(reg) _va,
            in(reg) _asid,
        )
    }
}

pub(crate) struct PageTableArchRiscv64;

impl PageTableHal for PageTableArchRiscv64 {
    type PTE = PageTableEntryRiscv64;
    const DEFAULT_ATTRIBUTES: MemoryAttributes = MemoryAttributes::empty();
    const MAX_ENTRIES: usize = MAX_ENTRIES;

    /// Zero a page of memory
    ///
    /// # Safety
    /// This function is unsafe because it operates on raw pointers. It requires the caller to ensure the VA passed in
    /// is mapped.
    unsafe fn zero_page(page: VirtualAddress) {
        // This cast must occur as a mutable pointer to a u8, as otherwise the compiler can optimize out the write,
        // which must not happen as that would violate break before make and have garbage in the page table.
        unsafe { ptr::write_bytes(Into::<u64>::into(page) as *mut u8, 0, PAGE_SIZE as usize) };
    }

    // Sv48 is the 4-level equivalent. Sv57 is a thing, but not widely supported
    // (yet?). This can be detected by writing the desired `MODE` to `satp` and
    // reading it back (WARL).
    fn paging_type_supported(paging_type: PagingType) -> PtResult<()> {
        match paging_type {
            PagingType::Paging5Level => Ok(()),
            PagingType::Paging4Level => Ok(()),
        }
    }

    fn get_zero_va(paging_type: PagingType) -> PtResult<VirtualAddress> {
        match paging_type {
            PagingType::Paging5Level => Ok(ZERO_VA_5_LEVEL.into()),
            PagingType::Paging4Level => Ok(ZERO_VA_4_LEVEL.into()),
        }
    }

    fn invalidate_tlb(va: VirtualAddress) {
        invalidate_tlb(va);
    }

    fn get_max_va(paging_type: PagingType) -> PtResult<VirtualAddress> {
        match paging_type {
            PagingType::Paging5Level => Ok(MAX_VA_5_LEVEL.into()),
            PagingType::Paging4Level => Ok(MAX_VA_4_LEVEL.into()),
        }
    }

    fn is_table_active(base: u64) -> bool {
        read_satp() == (base >> (SATP_PPN_SHIFT) & SATP_PPN_MASK)
    }

    unsafe fn install_page_table(base: u64) -> PtResult<()> {
        // TODO!!! Need to pass in PagingType as well!!!
        let mode = 9 << 60; // sv48
        unsafe {
            write_satp(base >> SATP_PPN_SHIFT | mode);
        }
        Ok(())
    }

    fn level_supports_pa_entry(level: crate::structs::PageLevel) -> bool {
        matches!(level, PageLevel::Level3 | PageLevel::Level2 | PageLevel::Level1)
    }

    fn get_self_mapped_base(level: PageLevel, va: VirtualAddress, paging_type: PagingType) -> u64 {
        match paging_type {
            PagingType::Paging4Level => match level {
                // PML5 is not used in 4-level paging, so we return an unimplemented error.
                LVL5 => unimplemented!(),
                LVL4 => FOUR_LEVEL_LVL4_SELF_MAP_BASE,
                LVL3 => FOUR_LEVEL_LVL3_SELF_MAP_BASE + (SIZE_4KB * va.get_index(LVL4)),
                LVL2 => {
                    FOUR_LEVEL_LVL2_SELF_MAP_BASE + (SIZE_2MB * va.get_index(LVL4)) + (SIZE_4KB * va.get_index(LVL3))
                }
                LVL1 => {
                    FOUR_LEVEL_LVL1_SELF_MAP_BASE
                        + (SIZE_1GB * va.get_index(LVL4))
                        + (SIZE_2MB * va.get_index(LVL3))
                        + (SIZE_4KB * va.get_index(LVL2))
                }
            },
            PagingType::Paging5Level => match level {
                LVL5 => FIVE_LEVEL_LVL5_SELF_MAP_BASE,
                LVL4 => FIVE_LEVEL_LVL4_SELF_MAP_BASE + (SIZE_4KB * va.get_index(LVL5)),
                LVL3 => {
                    FIVE_LEVEL_LVL3_SELF_MAP_BASE + (SIZE_2MB * va.get_index(LVL5)) + (SIZE_4KB * va.get_index(LVL4))
                }
                LVL2 => {
                    FIVE_LEVEL_LVL2_SELF_MAP_BASE
                        + (SIZE_1GB * va.get_index(LVL5))
                        + (SIZE_2MB * va.get_index(LVL4))
                        + (SIZE_4KB * va.get_index(LVL3))
                }
                LVL1 => {
                    FIVE_LEVEL_LVL1_SELF_MAP_BASE
                        + (SIZE_512GB * va.get_index(LVL5))
                        + (SIZE_1GB * va.get_index(LVL4))
                        + (SIZE_2MB * va.get_index(LVL3))
                        + (SIZE_4KB * va.get_index(LVL2))
                }
            },
        }
    }

    fn invalidate_tlb_all() {
        // SAFETY: inline asm is inherently unsafe because Rust can't reason about it. In this case we are invalidating
        // the TLB, which is a safe operation.
        #[cfg(all(not(test), target_arch = "riscv64"))]
        unsafe {
            asm!("sfence.vma x0, x0")
        }
    }
}

unsafe fn write_satp(_value: u64) {
    #[cfg(all(not(test), target_arch = "riscv64"))]
    {
        unsafe {
            asm!("csrw satp, {}", in(reg) _value, options(nostack));
        }
    }
}

fn read_satp() -> u64 {
    let mut _value = 0u64;
    #[cfg(all(not(test), target_arch = "riscv64"))]
    {
        unsafe {
            asm!("csrr {}, satp", out(reg) _value, options(nostack));
        }
    }

    _value
}

/// Checks if the given address is canonical.
fn check_canonical_range(address: u64, size: u64, paging_type: PagingType) -> PtResult<()> {
    // For a canonical address, the bits 63 though the max bit supported by the
    // paging type must be all 0s or all 1s. Get the mask for this range.
    let max_bit = paging_type.linear_address_bits() - 1;
    let mask = u64::MAX << max_bit;

    if (address & mask) != 0 && (address & mask) != mask {
        return Err(crate::PtError::InvalidParameter);
    }

    // Check that the end address is also canonical without spanning non-canonical addresses.
    let size = size.checked_sub(1).ok_or(crate::PtError::InvalidMemoryRange)?;
    let end_address = address.checked_add(size).ok_or(crate::PtError::InvalidMemoryRange)?;
    if (end_address & mask) != (address & mask) {
        return Err(crate::PtError::InvalidMemoryRange);
    }

    Ok(())
}

#[cfg(test)]
mod unittests {
    use super::*;
    use crate::structs::VirtualAddress;

    #[test]
    fn test_zero_page_zeros_entire_page() {
        // Allocate a page-sized Vec<u8> and fill it with non-zero values
        let mut page = vec![0xAAu8; PAGE_SIZE as usize];
        let va = VirtualAddress::new(page.as_mut_ptr() as u64);

        // SAFETY: We have exclusive access to the page buffer
        unsafe {
            PageTableArchRiscv64::zero_page(va);
        }

        // Assert all bytes are zero
        assert!(page.iter().all(|&b| b == 0), "Not all bytes were zeroed");
    }

    #[test]
    fn test_check_canonical_range_4_level() {
        let paging_type = PagingType::Paging4Level;

        // Check the full lower address range.
        assert!(check_canonical_range(0x0000_0000_0000_0000, 1 << 47, paging_type).is_ok());

        // Check the full upper address range.
        assert!(check_canonical_range(0xFFFF_8000_0000_0000, 1 << 47, paging_type).is_ok());

        // Check going into the non-canonical range.
        assert!(check_canonical_range(0x0000_7FFF_FFFF_F000, 2 * PAGE_SIZE, paging_type).is_err());

        // Check fully non-canonical range.
        assert!(check_canonical_range(0x8d48_0000_0000_0000, PAGE_SIZE, paging_type).is_err());

        // Checking coming out of the non-canonical range.
        assert!(check_canonical_range(0xFFFF_0000_0000_0000, 0x8F00_0000_0000, paging_type).is_err());

        // Check spanning non-canonical addresses.
        assert!(check_canonical_range(0x0000_0000_0000_0000, 0xFFFF_FFFF_FFFF_F000, paging_type).is_err());
    }

    #[test]
    fn test_check_canonical_range_5_level() {
        let paging_type = PagingType::Paging5Level;

        // Check the full lower address range.
        assert!(check_canonical_range(0x0000_0000_0000_0000, 1 << 56, paging_type).is_ok());

        // Check the full upper address range.
        assert!(check_canonical_range(0xFF00_0000_0000_0000, 1 << 56, paging_type).is_ok());

        // Check going into the non-canonical range.
        assert!(check_canonical_range(0x00FF_FFFF_FFFF_F000, 2 * PAGE_SIZE, paging_type).is_err());

        // Check fully non-canonical range.
        assert!(check_canonical_range(0x8d48_0000_0000_0000, PAGE_SIZE, paging_type).is_err());

        // Checking coming out of the non-canonical range.
        assert!(check_canonical_range(0xFE00_0000_0000_0000, 0x1_FF00_0000_0000, paging_type).is_err());

        // Check spanning non-canonical addresses.
        assert!(check_canonical_range(0x0000_0000_0000_0000, 0xFFFF_FFFF_FFFF_F000, paging_type).is_err());
    }
}
