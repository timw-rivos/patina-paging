//! Data structures and constants for riscv64 page table entries and address translation.
//!
//! ## License
//!
//! Copyright (c) Rivos, Inc.
//!
//! SPDX-License-Identifier: Apache-2.0
//!
use crate::{
    MemoryAttributes, PtResult,
    riscv64::{LVL1, LVL2, LVL3, LVL4, LVL5, invalidate_tlb},
    structs::{PageLevel, PhysicalAddress, VirtualAddress},
};
use bitfield_struct::bitfield;
use core::ptr::write_volatile;

const PA_PPN0_SHIFT: u64 = 12;
const PA_PPN1_SHIFT: u64 = 21;
const PA_PPN2_SHIFT: u64 = 30;
const PA_PPN3_SHIFT: u64 = 39;
const PA_PPN4_SHIFT: u64 = 48;
const PA_PPN0_MASK: u64 = 0x1ff;
const PA_PPN1_MASK: u64 = 0x1ff;
const PA_PPN2_MASK: u64 = 0x1ff;
const PA_PPN3_MASK: u64 = 0x1ff;
const PA_PPN4_MASK: u64 = 0xff;

// The following definitions are the maximum virtual address for each level of the page table hierarchy. These are
// above the range generally supported by processors, but we only care that our zero VA and self-map aren't overwritten
pub(crate) const MAX_VA_5_LEVEL: u64 = 0xFFFD_FFFF_FFFF_FFFF;
pub(crate) const MAX_VA_4_LEVEL: u64 = 0xFFFF_FEFF_FFFF_FFFF;

// The following definitions are the zero VA for each level of the page table hierarchy. These are used to create a
// VA range that is used to zero pages before putting them in the page table. These addresses are calculated as the
// first VA in the penultimate index in the top level page table.
pub(crate) const ZERO_VA_5_LEVEL: u64 = 0xFFFE_0000_0000_0000;
pub(crate) const ZERO_VA_4_LEVEL: u64 = 0xFFFF_FF00_0000_0000;

// The following definitions are the address within the self map that points to that level of the page table
// given the overall paging scheme, 4 vs 5 level. This is determined by choosing the self map index for each
// level need to recurse into the self map, e.g. the top level entry is 0xFFFF_FFFF_FFFF_F000 because it is index
// 0x1FF for each level of the hierarchy and is in canonical form (e.g. bits 63:48 match bit 47).
pub(crate) const FIVE_LEVEL_LVL5_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_FFFF_F000;
pub(crate) const FIVE_LEVEL_LVL4_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_FFE0_0000;
pub(crate) const FIVE_LEVEL_LVL3_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_C000_0000;
pub(crate) const FIVE_LEVEL_LVL2_SELF_MAP_BASE: u64 = 0xFFFF_FF80_0000_0000;
pub(crate) const FIVE_LEVEL_LVL1_SELF_MAP_BASE: u64 = 0xFFFF_0000_0000_0000;

pub(crate) const FOUR_LEVEL_LVL4_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_FFFF_F000;
pub(crate) const FOUR_LEVEL_LVL3_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_FFE0_0000;
pub(crate) const FOUR_LEVEL_LVL2_SELF_MAP_BASE: u64 = 0xFFFF_FFFF_C000_0000;
pub(crate) const FOUR_LEVEL_LVL1_SELF_MAP_BASE: u64 = 0xFFFF_FF80_0000_0000;

#[rustfmt::skip]
#[bitfield(u64)]
pub struct PageTableEntryRiscv64 {
    pub valid: bool,       // 1 bit -  0 = PTE invalid, 1 = PTE is valid
    pub read: bool,        // 1 bit -  0 = Not readable, 1 = Readable
    pub write: bool,       // 1 bit -  0 = Not writeable, 1 = Writeable
    pub execute: bool,     // 1 bit -  0 = Not executable, 1 = Executable
    pub user: bool,        // 1 bit -  0 = Not accessible in user mode, 1 = Accessible in user mode
    pub global: bool,      // 1 bit -  0 = Local to the ASID, 1 = Entry in all address spaces
    pub accessed: bool,    // 1 bit -  0 = Not accessed, 1 = Acccessed
    pub dirty: bool,       // 1 bit -  0 = Not dirty, 1 = written by processor on access to page
    #[bits(2)]
    pub rsw: u8,           // 2 bits - The RSW field is reserved for use by supervisor software
    #[bits(9)]
    pub ppn0: u64,         // 9 bits - PPN0
    #[bits(9)]
    pub ppn1: u64,         // 9 bits - PPN1
    #[bits(9)]
    pub ppn2: u64,         // 9 bits - PPN2
    #[bits(9)]
    pub ppn3: u64,         // 9 bits - PPN3
    #[bits(8)]
    pub ppn4: u64,         // 8 bits - PPN4
    #[bits(7)]
    pub reserved: u64,     // 7 bits - reserved
    #[bits(2)]
    pub pbmt: u8,          // 2 bits - Reserved unless Svpbmt is implemented in the processor
    pub n: bool,           // 1 bit  - Reserved unless Svnapot is implemented in the processor
}

impl PageTableEntryRiscv64 {
    /// set all the memory attributes for the current entry
    fn set_attributes(&mut self, attributes: MemoryAttributes) {
        if attributes.contains(MemoryAttributes::ReadProtect) {
            self.set_read(false);
        } else {
            self.set_read(true);
        }

        if attributes.contains(MemoryAttributes::ReadOnly) {
            self.set_write(false);
        } else {
            self.set_write(true);
        }

        self.set_reserved(0);
        self.set_user(false);
        self.set_global(false);
        self.set_accessed(true);
        self.set_dirty(true);

        if attributes.contains(MemoryAttributes::ExecuteProtect) {
            self.set_execute(false);
        } else {
            self.set_execute(true);
        }
    }

    /// return the 44 bits table base address converted to canonical address
    pub fn get_canonical_page_table_base(&self) -> PhysicalAddress {
        let mut page_table_base_address = self.ppn0() << PA_PPN0_SHIFT;
        page_table_base_address |= self.ppn1() << PA_PPN1_SHIFT;
        page_table_base_address |= self.ppn2() << PA_PPN2_SHIFT;
        page_table_base_address |= self.ppn3() << PA_PPN3_SHIFT;
        page_table_base_address |= self.ppn4() << PA_PPN4_SHIFT;

        page_table_base_address.into()
    }

    /// Performs an overwrite of the table entry. This ensures that all fields
    /// are written to memory at once to avoid partial PTE edits causing unexpected
    /// behavior with speculative execution or when operating on the current mapping.
    pub fn swap(&mut self, other: &Self) {
        // Safety: This is safe because we are writing to a valid memory location that is owned by this struct and we
        // are not mutating the memory location in a way that would cause undefined behavior. We are simply overwriting
        // the entire entry atomically.
        unsafe { write_volatile(&mut self.0, other.0) };
    }
}

impl crate::arch::PageTableEntry for PageTableEntryRiscv64 {
    /// update all the fields and next table base address
    fn update_fields(
        &mut self,
        attributes: MemoryAttributes,
        pa: PhysicalAddress,
        _leaf_entry: bool,
        level: PageLevel,
        va: VirtualAddress,
    ) -> PtResult<()> {
        let mut copy = *self;

        let pa: u64 = pa.into();

        match level {
            PageLevel::Level1 => {
                let next_level_table_base = (pa >> PA_PPN0_SHIFT) & PA_PPN0_MASK;
                copy.set_ppn0(next_level_table_base);
            }
            PageLevel::Level2 => {
                let next_level_table_base = (pa >> PA_PPN1_SHIFT) & PA_PPN1_MASK;
                copy.set_ppn1(next_level_table_base);
            }
            PageLevel::Level3 => {
                let next_level_table_base = (pa >> PA_PPN2_SHIFT) & PA_PPN2_MASK;
                copy.set_ppn2(next_level_table_base);
            }
            PageLevel::Level4 => {
                let next_level_table_base = (pa >> PA_PPN3_SHIFT) & PA_PPN3_MASK;
                copy.set_ppn3(next_level_table_base);
            }
            PageLevel::Level5 => {
                let next_level_table_base = (pa >> PA_PPN4_SHIFT) & PA_PPN4_MASK;
                copy.set_ppn4(next_level_table_base);
            }
        }
        copy.set_valid(true);

        // update the memory attributes irrespective of new or old page table
        copy.set_attributes(attributes);

        let prev_valid = self.valid();
        self.swap(&copy);
        if prev_valid {
            invalidate_tlb(va);
        }
        Ok(())
    }

    fn get_present_bit(&self) -> bool {
        self.valid()
    }

    fn set_present_bit(&mut self, value: bool, va: VirtualAddress) {
        // PageTableEntryRiscv64 is Copy, so we can make a copy to modify and then swap it in
        let mut copy = *self;
        copy.set_valid(value);
        let prev_valid = self.valid();
        self.swap(&copy);
        if prev_valid {
            invalidate_tlb(va);
        }
    }

    fn get_next_address(&self) -> PhysicalAddress {
        self.get_canonical_page_table_base()
    }

    /// return all the memory attributes for the current entry
    fn get_attributes(&self) -> MemoryAttributes {
        let mut attributes = MemoryAttributes::empty();

        if !self.read() {
            attributes |= MemoryAttributes::ReadProtect;
        }

        if !self.write() {
            attributes |= MemoryAttributes::ReadOnly;
        }

        if !self.execute() {
            attributes |= MemoryAttributes::ExecuteProtect;
        }

        attributes
    }

    fn dump_entry(&self, va: VirtualAddress, level: PageLevel) -> PtResult<()> {
        let n = self.n() as u8;
        let pbmt = self.pbmt() as u8;
        let ppn4 = self.ppn4() as u64;
        let ppn3 = self.ppn3() as u64;
        let ppn2 = self.ppn2() as u64;
        let ppn1 = self.ppn1() as u64;
        let ppn0 = self.ppn0() as u64;
        let rsw = self.rsw() as u64;
        let dirty = self.dirty() as u8;
        let accessed = self.accessed() as u8;
        let global = self.global() as u8;
        let user = self.user() as u8;
        let execute = self.execute() as u8;
        let write = self.write() as u8;
        let read = self.read() as u8;
        let valid = self.valid() as u8;
        let depth = 2 * level.depth();
        let inv_depth = 8 - depth;
        let level_name = match level {
            LVL1 => "LVL1",
            LVL2 => "LVL2",
            LVL3 => "LVL3",
            LVL4 => "LVL4",
            LVL5 => "LVL5",
        };

        log::info!(
            "{:6}|{:depth$}[{} {}]{:inv_depth$}|{:01b}|{:011b}|{:08b}|{:09b}|{:09b}|{:09b}|{:09b}|{:02b}|{:01b}|{:01b}|{:01b}|{:01b}|{:01b}|{:01b}|{:01b}|{:01b}|",
            level_name,
            "",
            va,
            ((va + level.entry_va_size())? - 1)?,
            "",
            n,
            pbmt,
            ppn4,
            ppn3,
            ppn2,
            ppn1,
            ppn0,
            rsw,
            dirty,
            accessed,
            global,
            user,
            execute,
            write,
            read,
            valid,
            depth = depth,
            inv_depth = inv_depth,
        );

        Ok(())
    }

    fn dump_entry_header() {
        log::info!(
            "------------------------------------------------------------------------------------------------------------------------------------"
        );
        log::info!(
            "                                               63 62 61 60   54 53   46 45   37 36   28 27   19 18   10 9 8 7 6 5 4 3 2 1 0 "
        );
        log::info!(
            "                                               |N| PBMT |Rsvd  | PPN4  | PPN3  | PPN2  | PPN1  | PPN0  |RSW|D|A|G|U|X|W|R|V|"
        );
        log::info!(
            "------------------------------------------------------------------------------------------------------------------------------------"
        );
    }

    fn points_to_pa(&self, _level: PageLevel) -> bool {
        self.read() || self.write() || self.execute()
    }

    fn entry_ptr_address(&self) -> u64 {
        self as *const _ as u64
    }

    fn unmap(&mut self, va: VirtualAddress) {
        // PageTableEntryRiscv64 is Copy, so we can make a copy to modify and then swap it in
        let mut copy = *self;
        copy.0 = 0;
        let prev_valid = self.valid();
        self.swap(&copy);
        if prev_valid {
            invalidate_tlb(va);
        }
    }
}

#[cfg(test)]
#[coverage(off)]
mod tests {
    use super::*;
    use crate::MemoryAttributes;
    use crate::arch::PageTableEntry;
    use crate::structs::{PageLevel, PhysicalAddress, VirtualAddress};

    #[test]
    fn test_update_fields_sets_present_and_base_address() {
        let mut entry = PageTableEntryRiscv64::new();
        let pa = PhysicalAddress::from(0x1234_5678_9000u64);
        let attrs = MemoryAttributes::ExecuteProtect | MemoryAttributes::ReadOnly;

        entry.update_fields(attrs, pa, true, PageLevel::Level1, pa.into()).unwrap();

        assert!(entry.valid());
        assert_eq!(entry.get_attributes(), attrs);
    }

    #[test]
    fn test_set_and_get_attributes() {
        let mut entry = PageTableEntryRiscv64::new();

        // Test ReadProtect
        entry.set_attributes(MemoryAttributes::ReadProtect);
        assert!(!entry.valid());
        assert!(entry.get_attributes().contains(MemoryAttributes::ReadProtect));

        // Test ReadOnly
        entry.set_attributes(MemoryAttributes::ReadOnly);
        assert!(!entry.write());
        assert!(entry.get_attributes().contains(MemoryAttributes::ReadOnly));

        // Test ExecuteProtect
        entry.set_attributes(MemoryAttributes::ExecuteProtect);
        assert!(!entry.execute());
        assert!(entry.get_attributes().contains(MemoryAttributes::ExecuteProtect));

        // Test combination
        let mut attrs = MemoryAttributes::empty();
        attrs |= MemoryAttributes::ReadOnly | MemoryAttributes::ExecuteProtect;
        entry.set_attributes(attrs);
        assert!(!entry.write());
        assert!(!entry.execute());
    }

    #[test]
    fn test_swap_overwrites_entry() {
        let mut entry1 = PageTableEntryRiscv64::new();
        let mut entry2 = PageTableEntryRiscv64::new();

        entry1.set_valid(true);
        entry1.set_write(true);
        entry2.set_valid(false);
        entry2.set_write(false);

        entry1.swap(&entry2);

        assert_eq!(entry1.valid(), entry2.valid());
        assert_eq!(entry1.write(), entry2.write());
    }

    #[test]
    fn test_dump_entry_runs() {
        let mut entry = PageTableEntryRiscv64::new();
        entry.set_valid(true);
        entry.set_write(true);
        let va = VirtualAddress::from(0x1000u64);
        let level = PageLevel::Level1;
        // Should not panic or error
        let _ = entry.dump_entry(va, level);
    }
}
