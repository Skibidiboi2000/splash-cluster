#import <Foundation/Foundation.h>

#include "model/SplitWire.hpp"

#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model::split {
namespace {

std::optional<uint32_t> number32(id value) {
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    return std::nullopt;
  const double number = [value doubleValue];
  if (!std::isfinite(number) || number < 0 || number > UINT32_MAX ||
      std::floor(number) != number)
    return std::nullopt;
  return static_cast<uint32_t>(number);
}

} // namespace

Hello::Hello(std::string text) : body(std::move(text)) {
  if (body.empty())
    return;
  @autoreleasepool {
    NSData *data = [NSData dataWithBytes:body.data() length:body.size()];
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]])
      return;
    for (NSString *key in root) {
      id value = root[key];
      const std::string name(key.UTF8String);
      if ([value isKindOfClass:[NSString class]]) {
        NSData *bytes = [value dataUsingEncoding:NSUTF8StringEncoding];
        strings_[name] = std::string(static_cast<const char *>(bytes.bytes), bytes.length);
      } else if ([value isKindOfClass:[NSNumber class]]) {
        if (CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
          booleans_[name] = [value boolValue];
        } else if (const auto number = number32(value)) {
          numbers_[name] = *number;
        }
      } else if ([value isKindOfClass:[NSArray class]]) {
        std::vector<uint32_t> values;
        for (id item in value) {
          const auto number = number32(item);
          if (!number) {
            values.clear();
            break;
          }
          values.push_back(*number);
        }
        arrays_[name] = std::move(values);
      }
    }
  }
}

std::optional<uint32_t> Hello::number(std::string_view key) const {
  const auto found = numbers_.find(std::string(key));
  return found == numbers_.end() ? std::nullopt : std::optional<uint32_t>(found->second);
}

std::string_view Hello::text(std::string_view key) const {
  const auto found = strings_.find(std::string(key));
  return found == strings_.end() ? std::string_view{} : std::string_view(found->second);
}

bool Hello::query() const {
  const auto found = booleans_.find("query");
  return found != booleans_.end() && found->second;
}

std::optional<std::pair<uint32_t, uint32_t>> Hello::layers() const {
  const auto found = arrays_.find("layers");
  if (found == arrays_.end() || found->second.size() != 2)
    return std::nullopt;
  return std::pair(found->second[0], found->second[1]);
}

} // namespace splash::model::split
