#include "srsran/asn1/rrc/bcch_msg.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <algorithm>

template <typename T>
uint64_t bitstring_to_number(const T& bs) {
    uint64_t num = 0;
    for (uint32_t i = 0; i < bs.length(); ++i) {
        if (bs.get(i)) {
            num |= (1ULL << (bs.length() - 1 - i));
        }
    }
    return num;
}

void print_sib1(const asn1::rrc::bcch_dl_sch_msg_s& msg, asn1::SRSASN_CODE ret) {
    std::cout << "================ SIB1 DECODED VALUES ================" << std::endl;
    std::cout << "  Unpack Status              : " << (ret == asn1::SRSASN_SUCCESS ? "SUCCESS" : "PARTIAL / FAIL") << std::endl;
    
    try {
        auto& sib1 = msg.msg.c1().sib_type1();
        auto& cell_access = sib1.cell_access_related_info;
        
        // Print TAC (Tracking Area Code)
        uint64_t tac_val = bitstring_to_number(cell_access.tac);
        std::cout << "  Tracking Area Code (TAC)   : " << tac_val << std::endl;
        
        // Print Cell Identity
        uint64_t cell_id_val = bitstring_to_number(cell_access.cell_id);
        std::cout << "  Cell Identity              : " << cell_id_val 
                  << " (eNodeB ID: " << (cell_id_val >> 8) 
                  << ", Cell ID: " << (cell_id_val & 0xFF) << ")" << std::endl;

        // Print PLMN Identity List (with safety check to prevent segfaults on garbage)
        size_t plmn_size = cell_access.plmn_id_list.size();
        if (plmn_size > 0 && plmn_size <= 6) {
            std::cout << "  PLMN List (size=" << plmn_size << "):" << std::endl;
            for (size_t i = 0; i < plmn_size; ++i) {
                auto& plmn = cell_access.plmn_id_list[i].plmn_id;
                std::cout << "    - PLMN " << i + 1 << ": ";
                if (plmn.mcc_present) {
                    std::cout << "MCC=" << (int)plmn.mcc[0] << (int)plmn.mcc[1] << (int)plmn.mcc[2] << ", ";
                } else {
                    std::cout << "MCC=reused, ";
                }
                std::cout << "MNC=";
                for (size_t j = 0; j < plmn.mnc.size(); ++j) {
                    std::cout << (int)plmn.mnc[j];
                }
                std::cout << " (" << cell_access.plmn_id_list[i].cell_reserved_for_oper.to_string() << ")" << std::endl;
            }
        } else {
            std::cout << "  PLMN List                  : [Invalid size " << plmn_size << "]" << std::endl;
        }

        // Print Cell Barred status
        std::cout << "  Cell Barred                : " << cell_access.cell_barred.to_string() << std::endl;
        std::cout << "  Intra-frequency Reselection: " << cell_access.intra_freq_resel.to_string() << std::endl;
        std::cout << "  CSG Indication             : " << (cell_access.csg_ind ? "True" : "False") << std::endl;
        std::cout << "  Frequency Band Indicator   : " << (int)sib1.freq_band_ind << std::endl;
        
        // Print SI scheduling info (other SIBs)
        std::cout << "  SI Window Length           : " << sib1.si_win_len.to_string() << std::endl;
        
        size_t sched_size = sib1.sched_info_list.size();
        if (sched_size > 0 && sched_size <= 32) {
            std::cout << "  Scheduled SIBs:" << std::endl;
            for (size_t i = 0; i < sched_size; ++i) {
                auto& sched_info = sib1.sched_info_list[i];
                std::cout << "    - SI Message " << i + 1 << ":" << std::endl;
                std::cout << "      Periodicity: " << sched_info.si_periodicity.to_string() << std::endl;
                std::cout << "      Mapped SIBs: ";
                size_t sib_map_size = sched_info.sib_map_info.size();
                if (sib_map_size > 0 && sib_map_size <= 32) {
                    for (size_t j = 0; j < sib_map_size; ++j) {
                        std::cout << sched_info.sib_map_info[j].to_string() << " ";
                    }
                } else {
                    std::cout << "[None]";
                }
                std::cout << std::endl;
            }
        } else {
            std::cout << "  Scheduled SIBs             : [None or Invalid size " << sched_size << "]" << std::endl;
        }
    } catch (...) {
        std::cout << "  [Error reading some fields]" << std::endl;
    }
    std::cout << "=====================================================" << std::endl;
}

void try_unpack(const std::vector<uint8_t>& buffer, const std::string& name, int offset) {
    asn1::cbit_ref bref(buffer.data(), buffer.size());
    asn1::rrc::bcch_dl_sch_msg_s msg;
    auto ret = msg.unpack(bref);
    int dist = bref.distance();
    if (dist > 100) {
        std::cout << "Try " << name << ", Offset=" << offset 
                  << ", Ret=" << (int)ret << " (" << (ret == asn1::SRSASN_SUCCESS ? "SUCCESS" : "FAIL") 
                  << "), Consumed bits=" << dist << std::endl;
        print_sib1(msg, ret);
    }
}

int main() {
    // SIB1 Raw Bits decoded from MATLAB output
    uint8_t raw_bits[] = {
        0, 1, 0, 0, 1, 0, 0, 0,  0, 1, 0, 1, 0, 0, 0, 0,
        1, 1, 0, 0, 1, 0, 0, 0,  0, 1, 0, 0, 0, 0, 0, 1,
        0, 1, 1, 1, 0, 0, 0, 1,  0, 1, 1, 1, 1, 0, 1, 0,
        0, 0, 1, 1, 0, 1, 1, 0,  0, 0, 0, 0, 0, 0, 1, 1,
        0, 1, 0, 1, 1, 0, 0, 0,  0, 0, 0, 0, 0, 0, 1, 1,
        0, 1, 0, 1, 1, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 1,
        1, 0, 0, 1, 0, 0, 1, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 1,  0, 0, 0, 1, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 1,  0, 0, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 1, 1, 0, 0,  0, 0, 0, 1, 0, 0, 0, 1,
        1, 1, 1, 1, 0, 0, 1, 0,  0, 1, 0, 1, 0, 1, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0
    };
    int num_bits = 176;

    for (int offset = 0; offset < 16; ++offset) {
        int active_bits = num_bits - offset;
        if (active_bits < 100) break;

        // 1. MSB-first standard
        {
            std::vector<uint8_t> buffer((active_bits + 7) / 8, 0);
            for (int i = 0; i < active_bits; ++i) {
                if (raw_bits[i + offset]) buffer[i / 8] |= (1 << (7 - (i % 8)));
            }
            try_unpack(buffer, "MSB-first", offset);
        }

        // 2. LSB-first standard
        {
            std::vector<uint8_t> buffer((active_bits + 7) / 8, 0);
            for (int i = 0; i < active_bits; ++i) {
                if (raw_bits[i + offset]) buffer[i / 8] |= (1 << (i % 8));
            }
            try_unpack(buffer, "LSB-first", offset);
        }

        // 3. MSB-first, Reversed bytes
        {
            std::vector<uint8_t> buffer((active_bits + 7) / 8, 0);
            for (int i = 0; i < active_bits; ++i) {
                if (raw_bits[i + offset]) buffer[i / 8] |= (1 << (7 - (i % 8)));
            }
            std::reverse(buffer.begin(), buffer.end());
            try_unpack(buffer, "MSB-first (RevBytes)", offset);
        }

        // 4. LSB-first, Reversed bytes
        {
            std::vector<uint8_t> buffer((active_bits + 7) / 8, 0);
            for (int i = 0; i < active_bits; ++i) {
                if (raw_bits[i + offset]) buffer[i / 8] |= (1 << (i % 8));
            }
            std::reverse(buffer.begin(), buffer.end());
            try_unpack(buffer, "LSB-first (RevBytes)", offset);
        }
    }

    return 0;
}
