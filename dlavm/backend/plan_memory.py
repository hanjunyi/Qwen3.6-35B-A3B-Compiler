# Created by hanjunyi
# Copied compiler source; original authorship retained.
from dlavm import ne
from dlavm.driver import ir


class StorageNode:

    def __init__(self, byte_size):
        if isinstance(byte_size, ne.Expr):
            byte_size = byte_size.simplify(1).data
        self.byte_size = byte_size

    def get_address(self, offset, base_address):
        if offset == -1:
            return self.address + self.byte_size
        return self.address + offset + base_address

    def set_address(self, address=None):
        if address is None:
            return self.address + self.byte_size
        if isinstance(address, ne.Expr):
            address = address.simplify(1).data
        if hasattr(self, "address"):
            if self.address != address:
                print("*WARNING* : StorageNode new address dosen't match: ", self.address, address)
        self.address = address
        return self.address + self.byte_size

    def __str__(self):
        addr_hex = "0x%09x" % (self.address)
        return "|{0:^15}|{1:^12}*".format(addr_hex, str(self.byte_size)+" B")


class Storage:

    pingpong = ["runtime", "onchip", "hbm_rt"]

    def __init__(self):
        self.memo_ = {}
        self.free_ = []
        self.reservations = {}

    def reserve(self, storage_id, byte_size):
        """Record external/view capacity without changing logical reuse decisions."""
        if isinstance(byte_size, ne.Expr):
            byte_size = byte_size.simplify(1).data
        self.reservations[storage_id] = max(
            self.reservations.get(storage_id, 0), int(byte_size))

    def finalize_capacity(self):
        for memo in self.memo_.values():
            for storage_id, node in memo.items():
                node.byte_size = max(node.byte_size, self.reservations.get(storage_id, 0))


    # def malloc(self, prefix, data_byte):
    #     if prefix not in self.memo_.keys():
    #         self.memo_[prefix] = {}
    #     if prefix in self.pingpong:
    #         min_id, min_diff, found = None, None, 0
    #         for id in self.free_:
    #             if id not in self.memo_[prefix].keys():
    #                 continue
    #             storage = self.memo_[prefix][id]
    #             new_diff = storage.byte_size - data_byte
    #             if min_id is None:
    #                 min_id, min_diff = id, new_diff
    #             else:
    #                 if found:
    #                     if new_diff >= 0:
    #                         min_id = min_id if new_diff > min_diff else id
    #                         min_diff = min_diff if new_diff > min_diff else new_diff
    #                 else:
    #                     if new_diff >= 0:
    #                         min_id, min_diff = id, new_diff
    #                     else:
    #                         min_id = min_id if new_diff < min_diff else id
    #                         min_diff = min_diff if new_diff < min_diff else new_diff
    #             found = min_diff >= 0
    #         if min_id:
    #             if found:
    #                 self.free_.remove(min_id)
    #                 return min_id
    #             else:
    #                 self.memo_[prefix][min_id].byte_size -= min_diff
    #                 self.free_.remove(min_id)
    #                 return min_id
    #     id = f"{prefix}{len(self.memo_[prefix])}"
    #     self.memo_[prefix][id] = StorageNode(data_byte)
    #     return id
    def malloc(self, prefix, data_byte):
        if prefix not in self.memo_.keys():
            self.memo_[prefix] = {}
        if prefix in self.pingpong:
            best_id, best_diff = None, None
            for id in self.free_:
                if id not in self.memo_[prefix].keys():
                    continue
                storage = self.memo_[prefix][id]
                diff = storage.byte_size - data_byte
                # 空闲块比请求大一倍以上:不复用,避免小张量长期占住大块
                if diff >= data_byte:
                    continue
                # 需要膨胀超过一倍:不复用,避免破坏该块的尺寸级别(膨胀只增不减)
                if diff < 0 and storage.byte_size * 2 < data_byte:
                    continue
                if best_diff is None or abs(diff) < abs(best_diff):
                    best_id, best_diff = id, diff
            if best_id is not None:
                self.free_.remove(best_id)
                if best_diff < 0:
                    self.memo_[prefix][best_id].byte_size -= best_diff
                return best_id
        id = f"{prefix}{len(self.memo_[prefix])}"
        self.memo_[prefix][id] = StorageNode(data_byte)
        return id
    def free(self, id):
        for prefix in self.pingpong:
            if prefix in id:
                self.free_.append(id)

    def set_address(self, base_addr_map=None):
        if base_addr_map is None:
            for prefix in self.memo_.keys():
                addr = None
                for id in self.memo_[prefix].keys():
                    addr = self.memo_[prefix][id].set_address(addr)
        else:
            saved_prefix_addr = {}
            self.sort_keys = []
            for prefix, addr in base_addr_map.items():
                if prefix not in self.memo_.keys():
                    continue
                self.sort_keys.append(prefix)
                tp_saved = []
                while True:
                    if isinstance(addr, str):
                        tp_saved.append(addr)
                        if addr in saved_prefix_addr:
                            addr = saved_prefix_addr[addr]
                            break
                        addr = base_addr_map[addr]
                        if addr in tp_saved:
                            raise RuntimeError("AssignAddress has loop design, please check")
                    else:
                        break
                for id in self.memo_[prefix].keys():
                    addr = self.memo_[prefix][id].set_address(addr)
                saved_prefix_addr[prefix] = addr
            if len(self.sort_keys) < len(self.memo_.keys()):
                unassign = ", ".join(list(self.memo_.keys() - self.sort_keys))
                msg = f"AssignAddress has no [{unassign}] address, please check"
                raise RuntimeError(msg)

    def get_address(self, id, offset, base_address=0):
        for memo_ in self.memo_.values():
            if id in memo_.keys():
                storage = memo_[id]
                return storage.get_address(offset, base_address)
        print("could not find " + id + " storage!")
        exit(-1)

    def get_byte_size(self, id):
        for memo_ in self.memo_.values():
            if id in memo_.keys():
                storage = memo_[id]
                return storage.byte_size
        print("could not find " + id + " storage!")
        exit(-1)

    def gen_source(self, code="cpp"):
        source = ""
        for prefix in self.sort_keys:
            memo = self.memo_[prefix]
            if code == "cpp":
                source += f"// {prefix} storage define\n"
                for id, storage in memo.items():
                    addr_hex = "0x%09x" % (storage.address)
                    source += f"uint64_t {id} = {addr_hex}; "
                    source += f"// storage size: {storage.byte_size} B\n"
            elif code == "py":
                source += f"# {prefix} storage define\n"
                for id, storage in memo.items():
                    addr_hex = "0x%09x" % (storage.address)
                    source += f"{id} = {addr_hex} "
                    source += f"# storage size: {storage.byte_size} B\n"
        return source[:-1]

    def export(self, dtype="uint32_t", base_addr_map=None):
        with ir.Block() as source:
            for prefix in self.sort_keys:
                memo = self.memo_[prefix]
                source += ir.Annotation(f"{prefix} storage define")
                base = 0
                if base_addr_map is not None:
                    base = base_addr_map.get(prefix, 0)
                for id, storage in memo.items():
                    addr = storage.address + base
                    if dtype == "uint32_t":
                        addr_hex = "0x%08x" % (addr)
                    elif dtype == "uint64_t":
                        addr_hex = "0x%09x" % (addr)
                    else:
                        raise RuntimeError(f"Storage not support export with the type: {dtype}")
                    source += ir.Assign(str(id), addr_hex, dtype)
        return source

    def __str__(self):
        ret = "********************************************\n"
        ret += "*{0:^13}|{1:^15}|{2:^12}*\n".format("Storage ID", "Address", "Size")
        if hasattr(self, "sort_keys"):
            for prefix in self.sort_keys:
                memo = self.memo_[prefix]
                ret += "*------------------------------------------*\n"
                for id, storage in memo.items():
                    ret += "*{0:^13}".format(id) + str(storage) + "\n"
            ret += "********************************************"
            return ret
        else:
            for prefix, memo in self.memo_.items():
                ret += "*------------------------------------------*\n"
                for id, storage in memo.items():
                    ret += "*{0:^13}".format(id) + str(storage) + "\n"
            ret += "********************************************"
            return ret
