
function crc = crc8_j1850(data)
% CRC-8/SAE-J1850 calculation for AEB CAN messages.

    crc = uint8(255);
    polynomial = uint8(29);

    for k = 1:numel(data)

        crc = bitxor(crc, uint8(data(k)));

        for b = 1:8

            if bitand(crc, uint8(128)) ~= 0
                crc = bitxor(bitshift(crc, 1), polynomial);
            else
                crc = bitshift(crc, 1);
            end

        end
    end

    crc = bitxor(crc, uint8(255));

end
